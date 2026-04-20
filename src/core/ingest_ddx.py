import json
import chromadb
from sentence_transformers import SentenceTransformer
import time

# --- CONFIGURATION ---
DB_PATH = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/chroma_db"
MODEL_PATH = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models/embeddinggemma-300m-medical"
DDX_DIR = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/datasets/ddxplus/"
BATCH_SIZE = 24

# 1. Initialize
print("Initializing ChromaDB and Model...")
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(name="ddx_logic")
model = SentenceTransformer(MODEL_PATH, device="cpu")

# 2. Load Local DDX Mapping Files
print("Loading DDXPlus mapping files...")
with open(f"{DDX_DIR}release_evidences.json", 'r', encoding='utf-8') as f:
    evidence_map = json.load(f)

with open(f"{DDX_DIR}release_conditions.json", 'r', encoding='utf-8') as f:
    conditions = json.load(f)

# 3. Resume Logic
current_count = collection.count()
print(f"📊 Current records in ddx_logic: {current_count}")

# 4. Processing Loop
all_conditions = list(conditions.items())
batch_texts, batch_ids, batch_metadatas = [], [], []

print(f"🚀 Processing {len(all_conditions)} conditions into logic rules...")

for i, (cond_name, details) in enumerate(all_conditions):
    # Fast-forward for resumability
    if i < current_count:
        continue

    # Translate Symptom Codes to English for the embedding
    symptom_list = []
    for s_code in details.get('symptoms', {}).keys():
        # Get the English question/name from the evidence map
        s_data = evidence_map.get(s_code, {})
        s_name = s_data.get('question_en', s_code)
        symptom_list.append(s_name)

    # Construct the Logic String
    # This format helps the SLM "reason" during retrieval
    logic_text = (
        f"CONDITION: {cond_name}. "
        f"SYMPTOMS/EVIDENCE: {', '.join(symptom_list)}. "
        f"ICD-10: {details.get('icd10-id', 'N/A')}. "
        f"DIFFERENTIAL DIAGNOSIS LOGIC: If these symptoms are present, consider {cond_name}."
    )

    batch_texts.append(logic_text)
    batch_ids.append(f"ddx_{cond_name}")
    batch_metadatas.append({
        "source": "DDXPlus",
        "severity": details.get('severity', 3),
        "icd10": details.get('icd10-id', 'N/A')
    })

    # Batch Process
    if len(batch_texts) == BATCH_SIZE or i == len(all_conditions) - 1:
        embeddings = model.encode(batch_texts).tolist()
        collection.add(
            ids=batch_ids,
            documents=batch_texts,
            metadatas=batch_metadatas,
            embeddings=embeddings
        )
        print(f"✅ Ingested: {i + 1}/{len(all_conditions)}")

        batch_texts, batch_ids, batch_metadatas = [], [], []
        time.sleep(0.5)  # Small sleep for CPU

print("🎉 DDXPlus Logic Layer is now local and embedded!")