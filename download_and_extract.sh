#!/bin/bash
set -e

echo "Downloading models from ModelScope (Direct)..."

BASE_URL="https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master"

# 1. Pretrained Models
echo "Downloading pretrained_models.zip..."
wget -q --show-progress -c "$BASE_URL/pretrained_models.zip"
echo "Unzipping pretrained_models.zip..."
unzip -q -o pretrained_models.zip -d GPT_SoVITS
rm pretrained_models.zip

# 2. G2PW Model (Chinese G2P)
echo "Downloading G2PWModel.zip..."
wget -q --show-progress -c "$BASE_URL/G2PWModel.zip"
echo "Unzipping G2PWModel.zip..."
# Unzip to GPT_SoVITS/text/G2PWModel ?
# install.sh says: unzip ... -d GPT_SoVITS/text
mkdir -p GPT_SoVITS/text
unzip -q -o G2PWModel.zip -d GPT_SoVITS/text
rm G2PWModel.zip

# 3. UVR5 Weights (Voice Separation)
echo "Downloading uvr5_weights.zip..."
wget -q --show-progress -c "$BASE_URL/uvr5_weights.zip"
echo "Unzipping uvr5_weights.zip..."
# Zip contents usually go into tools/uvr5/uvr5_weights directly or we unzip to tools/uvr5
# Based on install.sh: unzip -q -o uvr5_weights.zip -d tools/uvr5
mkdir -p tools/uvr5
unzip -q -o uvr5_weights.zip -d tools/uvr5
rm uvr5_weights.zip

echo "Download complete."
