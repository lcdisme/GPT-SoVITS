import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import sys
import uvicorn
from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel
import torch

# Path setup
now_dir = os.getcwd()
sys.path.append(now_dir)
sys.path.append(f"{now_dir}/GPT_SoVITS")

from TTS_infer_pack.TTS import TTS, TTS_Config, clean_all_caches

# Global TTS engine
tts_engine = None
current_model_code = None

# Default reference audio path (to be verified)
DEFAULT_REF_PATH = "/Users/lichengdou/PycharmProjects/pythonProject/tts/ref_voice/small_ref.wav" 

MODELS = {
    "default": {
        "gpt": "/Users/lichengdou/PycharmProjects/pythonProject/tts/GPT_weights_v2Pro/my_voice_v2-e15.ckpt",
        "sovits": "/Users/lichengdou/PycharmProjects/pythonProject/tts/SoVITS_weights_v2Pro/my_voice_v2_e8_s600.pth",
        "version": "v2Pro",
        "ref_audio_path": "/Users/lichengdou/PycharmProjects/pythonProject/tts/ref_voice/small_ref.wav",
        "prompt_text": "我希望收听这本书的人,不用各种方式去欺骗他人",
        "prompt_lang": "zh"
    }
}

app = FastAPI()

class TTSInput(BaseModel):
    text: str
    model_code: str = "default"
    language: str = "zh"
    ref_audio_path: str = None
    prompt_text: str = None
    prompt_lang: str = "zh"
    # New exposed parameters with WebUI defaults
    text_split_method: str = "cut6" # Default to cut1 (WebUI default)
    top_k: int = 15
    top_p: float = 1.0
    temperature: float = 1.0
    speed_factor: float = 1.0
    fragment_interval: float = 0.3 # Pause seconds
    seed: int = -1 # Random seed
    repetition_penalty: float = 1.35
    parallel_infer: bool = False
    auto_release_memory: bool = False

def init_engine(model_code="default"):
    global tts_engine, current_model_code
    
    if model_code not in MODELS:
        raise ValueError(f"Model code '{model_code}' not found.")
        
    if current_model_code == model_code and tts_engine is not None:
        return

    model_conf = MODELS[model_code]
    
    # Configure parameters
    gpt_path = model_conf["gpt"]
    sovits_path = model_conf["sovits"]
    version = model_conf.get("version", "v2")
    
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    
    # Custom config dict for TTS_Config
    custom_config = {
        "custom": {
            "device": device,
            "is_half": False, # MPS/CPU often safer with float32
            "version": version,
            "t2s_weights_path": gpt_path,
            "vits_weights_path": sovits_path,
            "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
            "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
        }
    }
    
    cfg = TTS_Config(custom_config)
    tts_engine = TTS(cfg)
    current_model_code = model_code
    print(f"Initialized TTS engine with model: {model_code} on {device}")

@app.post("/tts")
def generate_speech(inp: TTSInput):
    global tts_engine, current_model_code
    try:
        init_engine(inp.model_code)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
        
    # Fetch model configuration to get defaults
    model_conf = MODELS.get(inp.model_code)
    if not model_conf:
         # Fallback to default if somehow not caught by init_engine, though init_engine runs first
         model_conf = MODELS["default"]

    # Fallback logic: Input -> Model Default -> Global Default (if any)
    ref_path = inp.ref_audio_path or model_conf.get("ref_audio_path") or DEFAULT_REF_PATH
    prompt_text = inp.prompt_text if inp.prompt_text is not None else model_conf.get("prompt_text", "")
    prompt_lang = inp.prompt_lang or model_conf.get("prompt_lang") or "zh"

    if not os.path.exists(ref_path):
        raise HTTPException(status_code=400, detail=f"Reference audio not found at {ref_path}. Please check configuration.")
        
    # Prepare inputs for TTS.run
    inputs = {
        "text": inp.text,
        "text_lang": inp.language,
        "ref_audio_path": ref_path,
        "prompt_text": prompt_text,
        "prompt_lang": prompt_lang,
        "text_split_method": inp.text_split_method,
        "batch_size": 1,
        "speed_factor": inp.speed_factor,
        "top_k": inp.top_k,
        "top_p": inp.top_p,
        "temperature": inp.temperature,
        "fragment_interval": inp.fragment_interval,
        "seed": inp.seed,
        "repetition_penalty": inp.repetition_penalty,
        "parallel_infer": inp.parallel_infer,
        "streaming_mode": False
    }
    
    # Run inference
    # TTS.run yields generators for streaming, but we want full result here for simplicity
    # or we can stream. The user said "provide 1 API", didn't specify streaming.
    # Non-streaming mode in TTS.run yields once with the full audio.
    
    try:
        generator = tts_engine.run(inputs)
        sr, audio_data = next(generator) # Get first chunk (should be full audio if not streaming)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
    finally:
        if "generator" in locals():
            generator.close()
        # Explicitly clean up large variables
        if "generator" in locals():
            del generator
        
        # Aggressively clear cache and run GC
        if tts_engine is not None:
             # Clear prompt cache to release tensors on device
             tts_engine.prompt_cache = {
                "ref_audio_path": None,
                "prompt_semantic": None,
                "refer_spec": [],
                "prompt_text": None,
                "prompt_lang": None,
                "phones": None,
                "bert_features": None,
                "norm_text": None,
                "aux_ref_audio_paths": [],
            }
        
        if inp.auto_release_memory:
            if tts_engine is not None:
                tts_engine.release_memory()
                del tts_engine
                tts_engine = None
            current_model_code = None

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        import gc
        gc.collect()
        
    # Return audio
    # Save to temp file and return? OR return bytes.
    # Returning bytes is better.
    import io
    import soundfile as sf
    
    buffer = io.BytesIO()
    sf.write(buffer, audio_data, sr, format='wav')
    
    # Explicitly clean up audio_data after use
    del audio_data
    
    buffer.seek(0)
    
    from fastapi.responses import Response
    return Response(content=buffer.read(), media_type="audio/wav")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9880)
