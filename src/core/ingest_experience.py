import os
import json
import time
import chromadb
from sentence_transformers import SentenceTransformer
import gc

# --- PATHS ---
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DB_PATH = os.path.join(ROOT_DIR, "chroma_db")
JSON_PATH = os.path.join(ROOT_DIR, "datasets", "PMC-Patients-V2.json")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "embeddinggemma-300m-medical")
CHECKPOINT_FILE = os.path.join(ROOT_DIR, "datasets", "ingestion_checkpoint.txt")

# --- SETTINGS ---
BATCH_SIZE = 24
SLEEP_TIME = 0.5
COMMIT_EVERY = 48


def resumable_ingest():
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name="clinical_experience")
    model = SentenceTransformer(MODEL_PATH, device="cpu")  # Keep GPU free

    # 1. Load Last Known ID
    last_id = None
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            last_id = f.read().strip()

    print(f"🔄 Resuming from Last ID: {last_id if last_id else 'Start'}")

    # 2. Load Dataset
    with open(JSON_PATH, 'r') as f:
        data = json.load(f)

    # 3. Processing Loop
    found_resume_point = False if last_id else True
    batch_queue = []

    for item in data:
        p_id = str(item.get('patient_id'))

        # Fast-forward to the last saved ID
        if not found_resume_point:
            if p_id == last_id:
                found_resume_point = True
            continue

        # Double check ChromaDB to be 100% safe
        existing = collection.get(ids=[p_id], include=[])
        if existing['ids']:
            continue

        batch_queue.append(item)

        if len(batch_queue) >= BATCH_SIZE:
            # Process Batch
            ids = [str(x.get('patient_id')) for x in batch_queue]
            texts = [f"document: {x.get('patient', '')}" for x in batch_queue]
            metadatas = [{"source": "PMC-Patients-V2", "gender": x.get('gender')} for x in batch_queue]

            embeddings = model.encode(texts, show_progress_bar=False).tolist()
            collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

            # Save Checkpoint
            with open(CHECKPOINT_FILE, 'w') as f:
                f.write(ids[-1])

            print(f"✅ Committed batch ending at ID: {ids[-1]}")
            batch_queue = []
            time.sleep(SLEEP_TIME)
            gc.collect()


if __name__ == "__main__":
    try:
        resumable_ingest()
    except KeyboardInterrupt:
        print("\n👋 Background ingestion paused. Progress is safe.")