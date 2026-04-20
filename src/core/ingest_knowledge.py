import os
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# 1. PATH CONFIGURATION
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))

DATASETS_DIR = os.path.join(BASE_DIR, "datasets")
MODELS_DIR = os.path.join(BASE_DIR, "models", "embeddinggemma-300m-medical")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")


def run_ingestion():
    # Load Model to GPU (MPS)
    print(f"⏳ Loading Medical Gemma from {MODELS_DIR}...")
    model = SentenceTransformer(MODELS_DIR, device="mps")

    # Initialize ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(name="verified_knowledge")

    batch_size = 64

    # --- PART 1: MEDRAG TEXTBOOKS ---
    textbook_path = os.path.join(DATASETS_DIR, "medrag_textbooks.parquet")
    if os.path.exists(textbook_path):
        print("\n📖 Processing MedRAG Textbooks...")
        df_text = pd.read_parquet(textbook_path)

        for i in tqdm(range(0, len(df_text), batch_size), desc="Textbooks"):
            batch_df = df_text.iloc[i: i + batch_size]

            # Formatting: document prefix + content column
            texts = [f"document: {content}" for content in batch_df['content'].tolist()]

            # Batch Encode on GPU
            embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=False).tolist()

            # Add to DB with 'textbook' tag
            collection.add(
                ids=[f"tx_{j}" for j in range(i, i + len(batch_df))],
                embeddings=embeddings,
                documents=batch_df['content'].tolist(),
                metadatas=[{"source": "textbook", "title": row['title']} for _, row in batch_df.iterrows()]
            )

    # --- PART 2: WIKIDOC ---
    wiki_path = os.path.join(DATASETS_DIR, "medical_meadow_wikidoc.parquet")
    if os.path.exists(wiki_path):
        print("\n📚 Processing WikiDoc...")
        df_wiki = pd.read_parquet(wiki_path)

        for i in tqdm(range(0, len(df_wiki), batch_size), desc="WikiDoc"):
            batch_df = df_wiki.iloc[i: i + batch_size]

            # Formatting: document prefix + Combined Input/Output for context
            combined_texts = [f"Question: {r['input']} Answer: {r['output']}" for _, r in batch_df.iterrows()]
            texts_to_embed = [f"document: {t}" for t in combined_texts]

            # Batch Encode on GPU
            embeddings = model.encode(texts_to_embed, batch_size=batch_size, show_progress_bar=False).tolist()

            # Add to DB with 'wikidoc' tag
            collection.add(
                ids=[f"wd_{j}" for j in range(i, i + len(batch_df))],
                embeddings=embeddings,
                documents=combined_texts,
                metadatas=[{"source": "wikidoc"} for _ in range(len(batch_df))]
            )

    print(f"\n✨ SUCCESS! Knowledge Base complete. Total vectors: {collection.count()}")


if __name__ == "__main__":
    # Prevent Mac from sleeping during long GPU tasks
    os.system('caffeinate -i &')
    run_ingestion()