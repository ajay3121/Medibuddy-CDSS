import os
import chromadb
from sentence_transformers import SentenceTransformer


class VectorEngine:
    def __init__(
            self,
            db_path="/Users/ajay/Documents/tagoreProject/HealthXGpt_1/chroma_db",
            models_dir="/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models"
    ):
        # 1. Resolve the absolute path to the local model directory
        self.model_path = os.path.join(models_dir, "embeddinggemma-300m-medical")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"❌ Local model not found at {self.model_path}")

        # 2. Initialize the model directly from local storage onto the M2 GPU
        print(f"Loading Medical Gemma Embedder from: {self.model_path}")
        self.model = SentenceTransformer(
            self.model_path,
            device="mps"
        )

        # 3. Connect to ChromaDB
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name="verified_knowledge")

        print("✅ Vector Engine Live: Using 768-dim Medical Gemma (Offline Mode)")

    def search(self, query: str, top_k: int = 3):
        """
        Takes a query (e.g., a list of symptoms), embeds it, and retrieves
        the most relevant clinical evidence from StatPearls.
        """
        # 4. Format the query. Gemma models perform best for retrieval when instructed.
        formatted_query = f"search_query: {query}"

        # 5. Encode the query to match the database dimensions
        query_embedding = self.model.encode(formatted_query, normalize_embeddings=True).tolist()

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )


# --- Local Testing Block ---
if __name__ == "__main__":
    engine = VectorEngine()

    # Simulate the payload coming from the Triage Nurse
    sample_symptoms = ["Headache", "Fever", "Chest tightness"]
    search_string = "Patient presenting with: " + ", ".join(sample_symptoms)

    print("\nQuerying StatPearls Database...")
    results = engine.search(search_string)

    print("\n--- Retrieved Evidence ---")
    if results and results['documents']:
        for i, doc in enumerate(results['documents'][0]):
            print(f"\n[Snippet {i + 1}]: {doc[:200]}...")  # Printing first 200 chars to keep terminal clean
    else:
        print("No results found.")