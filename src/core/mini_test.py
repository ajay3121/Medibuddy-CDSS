import os
import json
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# 🎯 THE TEST TARGETS
TARGET_DISEASES = ["diabetes", "hypertension"]

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
MODELS_DIR = os.path.join(ROOT_DIR, "models", "embeddinggemma-300m-medical")
JSON_PATH = os.path.join(ROOT_DIR, "datasets", "PMC-Patients-V2.json")


def pilot_test_ingest():
    print(f"🧪 Starting Pilot Test for: {TARGET_DISEASES}")
    with open(JSON_PATH, 'r') as f:
        data = json.load(f)

    # Filter for 100 clean cases of each
    pilot_data = []
    for disease in TARGET_DISEASES:
        matches = [item for item in data if disease in item.get('patient', '').lower()][:100]
        pilot_data.extend(matches)

    print(f"✅ Found {len(pilot_data)} pilot cases. Encoding on CPU (Ultra-Safe)...")

    model = SentenceTransformer(MODELS_DIR, device="cpu")

    # Encode all at once (it's only 200 records, your Mac won't even feel it)
    texts = [f"document: {item.get('patient', '')}" for item in pilot_data]
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)

    # Save Pilot Data
    np.save(os.path.join(ROOT_DIR, "datasets", "pilot_embeds.npy"), embeddings)
    with open(os.path.join(ROOT_DIR, "datasets", "pilot_patients.json"), 'w') as f:
        json.dump(pilot_data, f)

    print("✨ Pilot Knowledge Base Ready. Now we can test the Medibuddy reasoning!")


if __name__ == "__main__":
    pilot_test_ingest()