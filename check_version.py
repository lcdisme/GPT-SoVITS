import sys
import os

# Create a dummy TTS structure/imports to run process_ckpt logic
# We need to import get_sovits_version_from_path_fast from GPT_SoVITS.process_ckpt
sys.path.append(os.getcwd())
try:
    from GPT_SoVITS.process_ckpt import get_sovits_version_from_path_fast
    
    file_path = "/Users/lichengdou/PycharmProjects/pythonProject/tts/SoVITS_weights_v2Pro/my_voice_v2_e8_s600.pth"
    if os.path.exists(file_path):
        res = get_sovits_version_from_path_fast(file_path)
        print(f"File: {file_path}")
        print(f"Detected Version Result: {res}")
    else:
        print(f"File not found: {file_path}")

except ImportError:
    print("Could not import process_ckpt. Make sure you are in the root of the project.")
except Exception as e:
    print(f"Error: {e}")
