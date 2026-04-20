from huggingface_hub import snapshot_download
import os

# Destination folder
model_path = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models/DeepSeek-R1-Distill-Qwen-1.5B-Final"

print("🚀 Starting download of 3.4GB model weights...")
snapshot_download(
    repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    local_dir=model_path,
    local_dir_use_symlinks=False
)
print(f"✅ Success! Weights are now in: {model_path}")