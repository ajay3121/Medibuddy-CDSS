import json
import chromadb
from sentence_transformers import SentenceTransformer
import time

# 1. Setup the Database, Model, and Local Dataset Path
DB_PATH = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/chroma_db"
MODEL_PATH = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models/embeddinggemma-300m-medical"
JSONL_PATH = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/datasets/medbooks-18-cot.jsonl"
BATCH_SIZE = 24

print("Initializing ChromaDB and Model...")
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(name="reasoning_paths")
model = SentenceTransformer(MODEL_PATH, device="cpu")

# 2. Resumable Logic: Check where we left off
current_count = collection.count()
print(f"📊 Current records in collection: {current_count}")

# 3. Read the Local JSONL File and Ingest
batch_texts = []
batch_ids = []
batch_metadatas = []
total_ingested = current_count

print("🚀 Starting full-scale ingestion from local file. Press Ctrl+C to pause at any time.")

with open(JSONL_PATH, 'r', encoding='utf-8') as file:
    # Fast-forward the file pointer to our resume point
    if current_count > 0:
        print(f"⏩ Fast-forwarding past the first {current_count} records...")
        for _ in range(current_count):
            file.readline()

    for line in file:
        # Parse the JSON string into a Python dictionary
        item = json.loads(line.strip())

        # Extract the reasoning from the 'assistant' message
        assistant_response = ""
        for message in item.get('messages', []):
            if message.get('role') == 'assistant':
                assistant_response = message.get('content', '')
                break

        # Skip if there's no valid assistant reasoning
        if not assistant_response:
            continue

        # Format the data
        logic_text = f"REASONING PATH: {assistant_response}"

        # Extract the topic from the ID
        raw_id = item.get('id', f'cot_{total_ingested}')
        topic = raw_id.split('-')[-2] if '-' in raw_id else 'General Medicine'

        # Add to current batch
        batch_texts.append(logic_text)
        batch_ids.append(raw_id)
        batch_metadatas.append({"source": "MedQA-CoT", "topic": topic})

        total_ingested += 1

        # Process when the batch is full
        if len(batch_texts) == BATCH_SIZE:
            # Encode the whole batch at once
            embeddings = model.encode(batch_texts).tolist()

            collection.add(
                ids=batch_ids,
                documents=batch_texts,
                metadatas=batch_metadatas,
                embeddings=embeddings
            )

            print(f"✅ Saved up to record {total_ingested}...")

            # Clear the batches for the next round
            batch_texts, batch_ids, batch_metadatas = [], [], []

            # Let the CPU cool down to prevent thermal throttling
            time.sleep(1.5)

# 4. Catch any remaining items in the final partial batch
if batch_texts:
    embeddings = model.encode(batch_texts).tolist()
    collection.add(
        ids=batch_ids,
        documents=batch_texts,
        metadatas=batch_metadatas,
        embeddings=embeddings
    )
    print(f"✅ Saved final batch. Total: {total_ingested}")

print("🎉 Local MedQA-CoT Ingestion Complete!")