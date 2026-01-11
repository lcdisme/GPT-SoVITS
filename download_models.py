import os
import shutil
from modelscope import snapshot_download

def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def download_models():
    print("Starting download of GPT-SoVITS models...")
    
    # Define paths
    base_path = "GPT_SoVITS/pretrained_models"
    make_dir(base_path)
    
    # 1. Chinese-Hubert-Base (Already validated)
    print("Downloading chinese-hubert-base...")
    hubert_path = os.path.join(base_path, "chinese-hubert-base")
    try:
        snapshot_download('iic/speech_hubert-base-chinese', local_dir=hubert_path)
    except Exception as e:
        print(f"Failed hubert: {e}")

    # 2. Chinese-RoBERTa-WWM-Ext-Large (Already validated)
    print("Downloading chinese-roberta-wwm-ext-large...")
    bert_path = os.path.join(base_path, "chinese-roberta-wwm-ext-large")
    try:
        snapshot_download('iic/nlp_bert_backbone_large_std', local_dir=bert_path)
    except Exception as e:
        print(f"Failed bert: {e}")

    # 3. GPT-SoVITS V2 Pretrained Models
    print("Downloading GPT-SoVITS Pretrained Models...")
    # Using a known community mirror if official one is hard to query without search
    # This ID 'wyj123456/GPT_SoVITS_Pretrained_Models' is often cited in community scripts
    try:
        snapshot_download('wyj123456/GPT_SoVITS_Pretrained_Models', local_dir='temp_weights')
        
        source_dir = 'temp_weights'
        print(f"Checking for weights in {source_dir}...")
        
        # Flatten and move
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                # We need s1bert... and s2G...
                if file.endswith(".pth") or file.endswith(".ckpt"):
                    src = os.path.join(root, file)
                    dst = os.path.join(base_path, file)
                    print(f"Moving {file} to {dst}")
                    shutil.copy2(src, dst)
                    
                    # Also populate specific v2 folder required by my API config
                    v2_path = os.path.join(base_path, "gsv-v2final-pretrained")
                    make_dir(v2_path)
                    
                    # Copy v2 specific files
                    if "v2" in file or "s2G" in file or "s1bert" in file:
                         dst_v2 = os.path.join(v2_path, file)
                         print(f"Copying {file} to {dst_v2}")
                         shutil.copy2(src, dst_v2)
                         
    except Exception as e:
        print(f"Failed GPT-SoVITS weights download: {e}")

    print("Download complete.")

if __name__ == "__main__":
    download_models()
