import json
import os

# Path to your model's config
model_cfg_path = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models/DeepSeek-R1-Distill-Qwen-1.5B-4bit/config.json"

with open(model_cfg_path, 'r') as f:
    config = json.load(f)

# Add the missing quantization metadata
config["quantization_config"] = {
    "bits": 4,
    "group_size": 128,
    "quant_method": "bitsandbytes",  # or "awq"/"gptq" depending on your source, but bitsandbytes is standard for 4bit distill
    "load_in_4bit": True
}

with open(model_cfg_path, 'w') as f:
    json.dump(config, f, indent=4)

print("✅ config.json patched successfully!")