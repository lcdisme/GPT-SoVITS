import os
import sys

# Critical: Set this before importing torch to enable MPS fallback for missing operators
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import soundfile as sf
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
import argparse

# Default Configuration (Fallback)
DEFAULT_GPT_PATH = "/Users/lichengdou/PycharmProjects/pythonProject/tts/GPT_weights_v2Pro/my_voice_v2-e15.ckpt"
DEFAULT_SOVITS_PATH = "/Users/lichengdou/PycharmProjects/pythonProject/tts/SoVITS_weights_v2Pro/my_voice_v2_e8_s600.pth"
DEFAULT_REF_PATH = "/Users/lichengdou/PycharmProjects/pythonProject/tts/ref_voice/small_ref.wav"
DEFAULT_PROMPT_TEXT = "我希望收听这本书的人,不用各种方式去欺骗他人"
DEFAULT_PROMPT_LANG = "zh"

def parse_args():
    parser = argparse.ArgumentParser(description="TTS Local Inference CLI")
    
    # Required or Core Arguments
    parser.add_argument("--text", type=str, required=True, help="Text to synthesize")
    parser.add_argument("--output", type=str, default="output_local.wav", help="Output WAV file path")
    parser.add_argument("--output_srt", type=str, default=None, help="Output SRT file path (optional)")
    parser.add_argument("--lang", type=str, default="zh", help="Target language (zh, en, ja, etc.)")
    
    # Model Configuration
    parser.add_argument("--gpt_path", type=str, default=DEFAULT_GPT_PATH, help="Path to GPT model ckpt")
    parser.add_argument("--sovits_path", type=str, default=DEFAULT_SOVITS_PATH, help="Path to SoVITS model pth")
    parser.add_argument("--model_version", type=str, default="v2Pro", help="Model version (v2, v2Pro, etc.)")
    
    # Reference Audio Configuration
    parser.add_argument("--ref_audio", type=str, default=DEFAULT_REF_PATH, help="Path to reference audio")
    parser.add_argument("--prompt_text", type=str, default=DEFAULT_PROMPT_TEXT, help="Text content of reference audio")
    parser.add_argument("--prompt_lang", type=str, default=DEFAULT_PROMPT_LANG, help="Language of reference audio")
    
    # Inference Parameters
    parser.add_argument("--split_method", type=str, default="cut6", help="Text segmentation method")
    parser.add_argument("--top_k", type=int, default=15)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--speed", type=float, default=1.0, help="Speed factor")
    
    # Memory
    parser.add_argument("--no_release_memory", action="store_true", help="Disable auto memory release (faster for repeated usage in same process)")
    parser.add_argument("--fast", action="store_true", help="Enable fast mode (parallel execution, higher memory usage)")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 0. Environment Setup
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading models on {device}...")

    # 1. Initialize Configuration
    custom_config = {
        "custom": {
            "device": device,
            "is_half": False, 
            "version": args.model_version,
            "t2s_weights_path": args.gpt_path,
            "vits_weights_path": args.sovits_path,
            "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
            "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
            "lazy_load": not args.fast  # Default to lazy load (Low Mem) unless --fast is specified
        }
    }
    
    # 2. Load Models
    try:
        cfg = TTS_Config(custom_config)
        tts_engine = TTS(cfg)
        print("TTS Engine initialized successfully.")
    except Exception as e:
        print(f"Error initializing TTS engine: {e}")
        sys.exit(1)

    # 3. Prepare Inputs
    inputs = {
        "text": args.text,
        "text_lang": args.lang,
        "ref_audio_path": args.ref_audio,
        "prompt_text": args.prompt_text,
        "prompt_lang": args.prompt_lang,
        "text_split_method": args.split_method,
        "batch_size": 1,
        "speed_factor": args.speed,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "fragment_interval": 0.3,
        "seed": -1,
        "repetition_penalty": 1.35,
        "parallel_infer": False,
        "streaming_mode": False,
        "return_subtitle_info": True  # Request subtitle info
    }

    # 4. Run Inference
    print(f"Generating audio to {args.output}...")
    generator = None
    try:
        if not args.fast:
            print(f"Running in Low Memory Mode (Serial Execution)...")
            generator = tts_engine.run_pipeline_serial(inputs)
        else:
            print(f"Running in Fast Mode (Standard Execution)...")
            generator = tts_engine.run(inputs)
        
        # Unpack result (expecting triple if return_subtitle_info is True)
        sr, audio_data, subtitle_info = next(generator)
        
        # Save Audio
        sf.write(args.output, audio_data, sr)
        print(f"Success! Audio saved to {os.path.abspath(args.output)}")
        
        # Save Subtitles (SRT)
        srt_path = args.output_srt if args.output_srt else os.path.splitext(args.output)[0] + ".srt"
        
        def split_long_subtitle(text, start_time, end_time, max_chars=18, min_chars=5):
            """
            Advanced subtitle splitting using Jieba for semantic protection.
            Rules:
            1. Hard break at: 。？！；\n
            2. Soft break at: ，、： (if length enough)
            3. Semantic protection: Try not to break words.
            4. Interpolate timestamps based on visual length (CN=1, EN=0.5).
            """
            import jieba
            import re
            
            # --- Helpers ---
            def get_visual_len(s):
                """Calculate visual length: CN=1, EN/Num=0.5"""
                l = 0
                for char in s:
                    if '\u4e00' <= char <= '\u9fff': # CJK Unified Ideographs
                        l += 1
                    elif '\u3000' <= char <= '\u303f': # CJK Symbols and Punctuation
                        l += 1
                    else:
                        l += 0.5
                return l

            def recursive_split(segment_text, segment_start, segment_end):
                if not segment_text:
                    return []
                
                vis_len = get_visual_len(segment_text)
                if vis_len <= max_chars:
                    return [{"start": segment_start, "end": segment_end, "text": segment_text}]

                # 1. Hard Split (Priority High)
                # Keep delimiter with the preceding text
                hard_pattern = r'([^。？！；\n]+[。？！；\n]*)'
                parts = [p for p in re.findall(hard_pattern, segment_text) if p.strip()]
                
                # If hard split actually did something (more than 1 part, or 1 part but different from original due to strip/regex quirks?)
                # Actually if regex returns parts, we check if it is effective split
                if len(parts) > 1:
                   return interpolate_and_recurse(parts, segment_start, segment_end)

                # 2. Soft Split (Priority Medium)
                # Only if text is long enough
                soft_pattern = r'([^，、：\s]+[，、：\s]*)'
                parts = [p for p in re.findall(soft_pattern, segment_text) if p.strip()]
                
                # Merge short soft parts (Accumulation)
                if len(parts) > 1:
                    merged_parts = []
                    curr = ""
                    for p in parts:
                        if get_visual_len(curr + p) <= max_chars:
                            curr += p
                        else:
                            if curr: merged_parts.append(curr)
                            curr = p
                    if curr: merged_parts.append(curr)
                    
                    # If accumulation resulted in effectively valid lines, use them
                    # We accept result if it produced multiple lines OR if it produced 1 line that is SHORTER than original?
                    # No, if 1 line, it means we failed to split effectively.
                    if len(merged_parts) > 1:
                         return interpolate_and_recurse(merged_parts, segment_start, segment_end)
                    elif len(merged_parts) == 1 and merged_parts[0] != segment_text: # Should not happen usually unless logic error
                         return interpolate_and_recurse(merged_parts, segment_start, segment_end)
                         
                # 3. Semantic Split (Jieba)
                words = list(jieba.cut(segment_text))
                lines = []
                current_line = ""
                
                for word in words:
                    # If this single word is huge (e.g. chemical name > max_chars)
                    if get_visual_len(word) > max_chars:
                        # Flush current line
                        if current_line:
                            lines.append(current_line)
                            current_line = ""
                        # Force split the long word (fallback to dumb char split for this word)
                        # Here we just append it, assuming visual len calculation is robust enough or we accept occasional overflow
                        # Or recursive split it again? No, infinite loop risk if not careful.
                        # Ideally chunk it.
                        word_len = get_visual_len(word)
                        if word_len > max_chars:
                             # Simple 18-char chunking
                             chunk_size = int(max_chars) # rough approximation since visual len != char len
                             for i in range(0, len(word), chunk_size):
                                 lines.append(word[i:i+chunk_size])
                        else:
                             lines.append(word)
                        continue

                    # Try append
                    if get_visual_len(current_line + word) <= max_chars:
                        current_line += word
                    else:
                        if current_line: lines.append(current_line)
                        current_line = word
                
                if current_line:
                    lines.append(current_line)
                
                # If jieba split failed to reduce (still 1 line), forcing split is dangerous but maybe necessary?
                # But here 'lines' are constructed by max_chars constraint, so they ARE guaranteed to be <= max_chars (roughly).
                
                return interpolate_and_recurse(lines, segment_start, segment_end, recurse=False)

            def interpolate_and_recurse(parts, start, end, recurse=True):
                # Calculate weights based on visual length
                total_vis_len = sum(get_visual_len(p) for p in parts)
                if total_vis_len == 0: return []
                
                duration = end - start
                result = []
                curr_t = start
                
                for p in parts:
                    weight = get_visual_len(p) / total_vis_len
                    part_dur = duration * weight
                    p_start = curr_t
                    p_end = curr_t + part_dur
                    
                    if recurse:
                        sub_res = recursive_split(p, p_start, p_end)
                        result.extend(sub_res)
                    else:
                        result.append({"start": p_start, "end": p_end, "text": p})
                    
                    curr_t += part_dur
                
                return result

            # --- Main Entry ---
            return recursive_split(text, start_time, end_time)

        with open(srt_path, "w", encoding="utf-8") as f:
            index = 1
            for item in subtitle_info:
                start_time = item["start_time"]
                end_time = item["end_time"]
                text = item["text"]
                
                # Apply smart splitting
                chunks = split_long_subtitle(text, start_time, end_time)
                
                # Format time as HH:MM:SS,mmm
                def format_time(seconds):
                    m, s = divmod(seconds, 60)
                    h, m = divmod(m, 60)
                    ms = (seconds - int(seconds)) * 1000
                    return "%02d:%02d:%02d,%03d" % (h, m, s, ms)
                
                for chunk in chunks:
                    f.write(f"{index}\n")
                    f.write(f"{format_time(chunk['start'])} --> {format_time(chunk['end'])}\n")
                    f.write(f"{chunk['text'].strip()}\n\n")
                    index += 1
        
        print(f"Success! Subtitles saved to {os.path.abspath(srt_path)}")
        
    except Exception as e:
        print(f"Inference failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        # 5. Cleanup
        if generator is not None:
             generator.close()
            
        if not args.no_release_memory:
            print("Releasing memory...")
            tts_engine.release_memory()
            del tts_engine
            import gc
            gc.collect()

if __name__ == "__main__":
    main()
