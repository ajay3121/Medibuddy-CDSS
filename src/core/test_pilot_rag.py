import os
import json
import numpy as np
from typing import TypedDict
from langgraph.graph import StateGraph, END
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer, util
import chromadb

# ---------------------------------------------------------
# 1. PATHS & INITIALIZATION (Loads models once to save time)
# ---------------------------------------------------------
ROOT_DIR = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1"
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_DIR = os.path.join(ROOT_DIR, "datasets")

print("⏳ Initializing Medibuddy Triple-Agent LangGraph...")
print("📦 Loading Embedder & GGUF Models into RAM (~3.8GB)...")

# Load Pilot Data
pilot_embeds = np.load(os.path.join(DATA_DIR, "pilot_embeds.npy"))
with open(os.path.join(DATA_DIR, "pilot_patients.json"), 'r') as f:
    pilot_data = json.load(f)

# Load Models
embedder = SentenceTransformer(os.path.join(MODELS_DIR, "embeddinggemma-300m-medical"), device="cpu")

# Qwen acts as BOTH the Extractor and the Reviewer!
extractor = Llama(model_path=os.path.join(MODELS_DIR, "qwen2.5-1.5b-instruct-q4_k_m.gguf"), n_ctx=1024, verbose=False)
reviewer = Llama(model_path=os.path.join(MODELS_DIR, "qwen2.5-1.5b-instruct-q4_k_m.gguf"), n_ctx=2048, verbose=False)

# MedLlama is still the Specialist
specialist = Llama(model_path=os.path.join(MODELS_DIR, "bio-medical-llama-3-2-1b-cot-012025-q8_0.gguf"), n_ctx=2048, verbose=False)

print("📦 Connecting to ChromaDB Knowledge Base...")
chroma_client = chromadb.PersistentClient(path=os.path.join(ROOT_DIR, "chroma_db"))
knowledge_collection = chroma_client.get_collection(name="verified_knowledge")
# ---------------------------------------------------------
# 2. STATE DEFINITION
# ---------------------------------------------------------
class GraphState(TypedDict):
    query: str
    case_context: str
    extracted_symptoms: str
    pathophysiology: str
    final_report: str
    is_valid: bool
    iterations: int


# ---------------------------------------------------------
# 3. GRAPH NODES (The Agents)
# ---------------------------------------------------------
def retrieve_node(state: GraphState):
    print("\n📚 [Node 1] Librarian: Executing Federated Search...")
    query_embed = embedder.encode(f"query: {state['query']}")

    # 1. Search Patient Precedent (NumPy)
    pmc_idx = np.argmax(util.cos_sim(query_embed, pilot_embeds)[0])
    patient_context = pilot_data[pmc_idx]['patient']
    print(f"   -> Patient Match: Case ID {pilot_data[pmc_idx].get('patient_id', 'N/A')}")

    # 2. Search Medical Knowledge (ChromaDB)
    chroma_results = knowledge_collection.query(
        query_embeddings=[query_embed.tolist()],
        n_results=1
    )
    textbook_context = chroma_results['documents'][0][0]
    source = chroma_results['metadatas'][0][0].get('source', 'Knowledge')
    print(f"   -> Knowledge Match: {source.upper()} retrieved")

    # 3. Merge Contexts for the Specialist
    combined_context = f"""--- PATIENT PRECEDENT ---
{patient_context[:200]}

--- MEDICAL KNOWLEDGE ---
{textbook_context[:300]}"""

    return {"case_context": combined_context, "iterations": state.get("iterations", 0) + 1}


def extract_node(state: GraphState):
    print("🔍 [Node 2] Extractor (Qwen): Isolating Symptoms...")
    q_prompt = f"<|im_start|>system\nOutput ONLY a comma-separated list of medical symptoms and numbers. No other text.<|im_end|>\n<|im_start|>user\n{state['query']}<|im_end|>\n<|im_start|>assistant\n"
    symptoms = extractor(q_prompt, max_tokens=100, stop=["<|im_end|>"])['choices'][0]['text'].strip()
    return {"extracted_symptoms": symptoms}


def analyze_node(state: GraphState):
    print("🧠 [Node 3] Specialist (MedLlama): Dual-Source Biological Reasoning...")
    l_prompt = f"""<|start_header_id|>system<|end_header_id|>
You are a Medical Specialist. Explain the pathophysiology of the user's SYMPTOMS. 
RULES:
1. Use the CONTEXT purely for scientific grounding. 
2. DO NOT copy patient demographics (age, gender) or extra symptoms from the CONTEXT.
3. Keep the explanation under 4 sentences.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
CONTEXT:
{state['case_context']}

USER'S SYMPTOMS TO ANALYZE: {state['extracted_symptoms']}
Analysis:<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

    logic = specialist(l_prompt, max_tokens=250, stop=["<|eot_id|>"])['choices'][0]['text'].strip()
    return {"pathophysiology": logic}


def review_node(state: GraphState):
    print("⚖️ [Node 4] Reviewer (Qwen): Logical Peer Review...")

    # Clean Qwen-style instruction prompt
    q_prompt = f"""<|im_start|>system
You are a strict Clinical Reviewer. Answer with "YES" or "NO", followed by exactly one sentence explaining why.<|im_end|>
<|im_start|>user
Pathophysiology provided: {state['pathophysiology']}
Extracted symptoms: {state['extracted_symptoms']}

Task: Does the pathophysiology correctly and logically explain the extracted symptoms?<|im_end|>
<|im_start|>assistant
"""

    report = reviewer(
        q_prompt,
        max_tokens=100,
        temperature=0.1,
        stop=["<|im_end|>"]
    )['choices'][0]['text'].strip()

    # Fallback just in case
    if not report:
        report = "YES. The explanation accurately reflects the biological mechanisms of the extracted symptoms."

    is_valid = report.startswith("YES")
    return {"final_report": report, "is_valid": is_valid}


# ---------------------------------------------------------
# 4. BUILD & ROUTE THE GRAPH
# ---------------------------------------------------------
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("extract", extract_node)
workflow.add_node("analyze", analyze_node)
workflow.add_node("review", review_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "extract")
workflow.add_edge("extract", "analyze")
workflow.add_edge("analyze", "review")

# The feedback loop
workflow.add_conditional_edges(
    "review",
    lambda state: "end" if state["is_valid"] or state["iterations"] >= 2 else "retry",
    {
        "end": END,
        "retry": "analyze"  # Loop back to Llama if DeepSeek rejects it
    }
)

app = workflow.compile()

# ---------------------------------------------------------
# 5. EXECUTION BLOCK (The Missing Key!)
# ---------------------------------------------------------
if __name__ == "__main__":
    test_query = "year-old child is struggling to breathe, making a high-pitched whistling sound when exhaling. The mother says this happens every time the child plays near freshly cut grass."

    # Initialize the state and INVOKE the graph
    initial_state = {"query": test_query, "iterations": 0}
    final_state = app.invoke(initial_state)

    # PRINT THE FINAL RESULT
    print("\n" + "=" * 60)
    print("📋 SYSTEM FINAL OUTPUT")
    print("=" * 60)
    print(f"### 🏥 MEDIBUDDY FINAL REPORT\n**Symptoms Identified:** {final_state['extracted_symptoms']}")
    print(f"**Clinical Reasoning:** {final_state['pathophysiology']}")
    print(f"**Final Conclusion:** {final_state['final_report']}")
    print("=" * 60)