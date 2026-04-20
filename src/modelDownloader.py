import os
from huggingface_hub import snapshot_download


def download_medibuddy_models():
    """
    Explicitly downloads all required models for the Medibuddy multi-agent system
    into a local directory for offline, academic evaluation.
    """
    base_dir = os.path.abspath("./models")
    os.makedirs(base_dir, exist_ok=True)

    # Define the models required for the 5GB RAM pipeline
    model_registry = {
        "embeddinggemma-300m-medical": "sentence-transformers/embeddinggemma-300m-medical",
        "Qwen2.5-1.5B-Instruct-4bit": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "DeepSeek-R1-Distill-Qwen-1.5B-4bit": "mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit"
    }

    print("Initiating local model downloads for Medibuddy...\n")

    for local_name, repo_id in model_registry.items():
        local_path = os.path.join(base_dir, local_name)
        print(f"📥 Fetching: {repo_id}")
        print(f"📂 Destination: {local_path}")

        # Download strictly to the local directory without hidden cache symlinks
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_path,
            local_dir_use_symlinks=False,
            # Exclude massive original weights if we only need the MLX/Safetensors
            ignore_patterns=["*.pt", "*.bin"]
        )
        print(f"✅ Successfully localized: {local_name}\n")


if __name__ == "__main__":
    download_medibuddy_models()