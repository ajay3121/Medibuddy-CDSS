import os
import chromadb
from sentence_transformers import SentenceTransformer

# 1. PATHS (Ensure these match your ingestion script)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
MODELS_DIR = os.path.join(BASE_DIR, "models", "embeddinggemma-300m-medical")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")


def test_librarian():
    print("⏳ Initializing Test Environment...")

    # Load Model (CPU is fine for a single query test)
    model = SentenceTransformer(MODELS_DIR, device="mps")

    # Connect to your newly built DB
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name="verified_knowledge")

    print(f"✅ Connected to Database. Total Vectors: {collection.count()}")

    # --- TEST CASE 1: GENERAL MEDICAL SEARCH ---
    query_text = "What are the common symptoms of Type 2 Diabetes?"
    print(f"\n🔍 SEARCHING: '{query_text}'")

    # Gemma Rule: Prefix query with "query: "
    query_vector = model.encode(f"query: {query_text}", normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=2
    )

    for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
        print(f"\nResult {i + 1} [Source: {meta['source'].upper()}]:")
        print(f"Content: {doc[:300]}...")

    # --- TEST CASE 2: METADATA FILTERING (TEXTBOOK ONLY) ---
    print("\n-------------------------------------------")
    print("🧪 TESTING FILTER: Fetching ONLY from Textbooks...")

    filtered_results = collection.query(
        query_embeddings=[query_vector],
        where={"source": "textbook"},  # This uses the tag we added!
        n_results=1
    )

    if filtered_results['documents'][0]:
        doc = filtered_results['documents'][0][0]
        meta = filtered_results['metadatas'][0][0]
        print(f"✅ Filter Success! Source: {meta['source']}")
        print(f"Book Title: {meta.get('title', 'Unknown')}")
        print(f"Content: {doc[:200]}...")


if __name__ == "__main__":
    test_librarian()