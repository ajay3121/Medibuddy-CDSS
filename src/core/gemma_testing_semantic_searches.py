import os
import json
import re
import chromadb
from typing import TypedDict
from langgraph.graph import StateGraph, END
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer

# 1. PATHS & INITIALIZATION
ROOT_DIR = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1"
LEGACY_DB_PATH = "/Users/ajay/Documents/tagoreProject/HealthXGpt/src/lobes/healthxgpt_db"
MODELS_DIR = os.path.join(ROOT_DIR, "models")
CORE_DIR = os.path.join(ROOT_DIR, "src", "core")

print("⏳ Initializing Medibuddy Unified Engine (400k+ Records)...")

# Load prompts
with open(os.path.join(CORE_DIR, "prompts.json"), "r") as f:
    med_prompts = json.load(f)

# Optimized Medical Embedding Model (300M)
embedder = SentenceTransformer(os.path.join(MODELS_DIR, "embeddinggemma-300m-medical"), device="cpu")

# UNIFIED GEMMA-4 E4B MODEL
gemma_model = Llama(
    model_path=os.path.join(MODELS_DIR, "google_gemma-4-E4B-it-Q4_K_M.gguf"),
    n_ctx=4096,
    verbose=False,
    n_threads=6
)

active_client = chromadb.PersistentClient(path=os.path.join(ROOT_DIR, "chroma_db"))
legacy_client = chromadb.PersistentClient(path=LEGACY_DB_PATH)


# 2. STATE DEFINITION
class GraphState(TypedDict):
    query: str
    symptoms: str
    final_context: str
    logic: str
    review: str
    is_valid: bool
    iterations: int
    search_query: str


# 3. UTILITIES
def format_gemma_prompt(system_msg, user_msg, activate_thinking=False):
    think_token = "<|think|>" if activate_thinking else ""
    return f"<|turn|>system\n{think_token}{system_msg}<turn|>\n<|turn|>user\n{user_msg}<turn|>\n<|turn|>model\n"


# 4. NODES
def extract_node(state: GraphState):
    """NODE 1: THE GENERATOR
    Gemma-4 generates a 'Clinical Search Protocol' to expand the query semantics.
    """
    print("🔍 [Node 1] Generator: Expanding Query Semantics...")
    system = "You are a Medical Research Assistant. Based on symptoms, predict the medical terms and conditions a doctor would search for. Output ONLY a valid JSON."
    user = f"Patient presentation: {state['query']}"

    prompt = format_gemma_prompt(system, user, activate_thinking=True) + "{"
    res = gemma_model(prompt, max_tokens=256, stop=["<turn|>"])['choices'][0]['text'].strip()

    try:
        data = json.loads("{" + re.search(r'\{.*\}', "{" + res, re.DOTALL).group(0))
        # Expansion: Merge original query with predicted clinical terms
        search_terms = f"{state['query']}, {', '.join(data.get('symptoms', []))}, {', '.join(data.get('vitals', []))}"
    except:
        search_terms = state['query']

    return {"symptoms": json.dumps(data) if 'data' in locals() else state['query'], "search_query": search_terms}


# def retrieve_and_judge_node(state: GraphState):
#     print("\n" + "=" * 50)
#     print("🔍 DEBUG: LIBRARIAN TELEMETRY")
#     print(f"🎯 Gemma-4 Generated Search Terms: {state['search_query']}")
#     print("=" * 50)
#
#     q_vec = embedder.encode(state['search_query']).tolist()
#
#     collections = [
#         ("clinical_experience", active_client),
#         ("ddx_logic", active_client),
#         ("verified_knowledge", active_client),
#         ("reasoning_paths", active_client),
#         ("statpearls_medical", legacy_client)
#     ]
#
#     aggregated_results = []
#     THRESHOLD = 1.1  # Relaxed to see more data
#
#     for name, client in collections:
#         try:
#             coll = client.get_collection(name)
#             res = coll.query(query_embeddings=[q_vec], n_results=1, include=["documents", "distances"])
#             dist = res['distances'][0][0]
#
#             # TELEMETRY: Show what each DB returned
#             print(f"\n📂 COLLECTION: {name.upper()}")
#             print(f"   📏 Distance: {dist:.4f}")
#             print(f"   📝 Record: {res['documents'][0][0][:250]}...")  # First 250 chars
#
#             if dist < THRESHOLD:
#                 aggregated_results.append(f"[{name.upper()}]: {res['documents'][0][0][:600]}")
#             else:
#                 print(f"   ❌ REJECTED: Distance too high (Noise).")
#         except Exception as e:
#             print(f"   ⚠️ Error querying {name}: {e}")
#
#     # The Gatekeeper Audit
#     if aggregated_results:
#         print(f"⚖️ [Node 3.5] Gatekeeper Audit: Selecting final context...")
#         raw_context = "\n\n".join(aggregated_results)
#         gate_prompt = format_gemma_prompt(
#             "You are a Clinical Gatekeeper. Review the following RETRIEVED DATA against the PATIENT QUERY. Discard academic noise or irrelevant demographics.",
#             f"PATIENT: {state['query']}\n\nRETRIEVED DATA:\n{raw_context}",
#             activate_thinking=True
#         )
#
#         filtered_res = gemma_model(gate_prompt, max_tokens=1024, stop=["<turn|>"])['choices'][0]['text'].strip()
#         clean_context = re.sub(r'<\|channel>.*?<channel\|>', '', filtered_res, flags=re.DOTALL).strip()
#
#         return {"final_context": clean_context}
#     else:
#         print("   ⚠️ All records rejected or noise. Proceeding with internal reasoning.")
#         return {"final_context": "No verified external data passed safety thresholds."}

def retrieve_and_rerank_node(state: GraphState):
    """
    NODE 2/3: THE HIGH-RECALL LIBRARIAN & RERANKER
    Fetches 25 candidates (5 per DB) and uses Gemma-4 to pick the 'Clinical Gold'.
    """
    print("\n" + "=" * 50)
    print("📚 [Node 2/3] High-Recall Librarian: Fetching 25 candidate records...")
    q_vec = embedder.encode(state['search_query']).tolist()

    collections = [
        ("clinical_experience", active_client),
        ("ddx_logic", active_client),
        ("verified_knowledge", active_client),
        ("reasoning_paths", active_client),
        ("statpearls_medical", legacy_client)
    ]

    candidates = []
    THRESHOLD = 1.15  # Wide net to catch "Long-Tail" medical cases

    for name, client in collections:
        try:
            coll = client.get_collection(name)
            # FETCHING 5 RECORDS PER COLLECTION FOR HIGH RECALL
            res = coll.query(query_embeddings=[q_vec], n_results=5, include=["documents", "distances"])

            for i in range(len(res['documents'][0])):
                dist = res['distances'][0][i]
                if dist < THRESHOLD:
                    doc = res['documents'][0][i]
                    candidates.append(f"[{name.upper()}]: {doc[:500]}")
                else:
                    print(f"   ⏩ Dropping {name} result {i + 1} (Dist {dist:.2f} - Noise)")
        except Exception as e:
            print(f"   ⚠️ Error querying {name}: {e}")
            continue

    print(f"   📊 Total Candidates for Reranking: {len(candidates)}")

    if not candidates:
        return {"final_context": "No verified data passed threshold. Proceeding with internal reasoning."}

    # NODE 3.5: THE AGENTIC RERANKER (Gatekeeper)
    print("⚖️ [Node 3.5] Agentic Reranker: Synthesizing the Top-K Evidence...")
    raw_pool = "\n\n".join(candidates)

    rerank_prompt = format_gemma_prompt(
        "You are a Senior Medical Consultant. Below is a pool of retrieved medical records. "
        "Select and synthesize ONLY the 3-5 most critical pieces of evidence that directly help diagnose the patient. "
        "Ignore redundant info and irrelevant demographics.",
        f"PATIENT QUERY: {state['query']}\n\nCANDIDATE POOL:\n{raw_pool}",
        activate_thinking=True
    )

    # Higher token limit for the synthesis process
    reranked_res = gemma_model(rerank_prompt, max_tokens=1024, stop=["<turn|>"])['choices'][0]['text'].strip()
    clean_context = re.sub(r'<\|channel>.*?<channel\|>', '', reranked_res, flags=re.DOTALL).strip()

    return {"final_context": clean_context}


def specialist_node(state: GraphState):
    print(f"🧠 [Node 5] Specialist: Differential Diagnosis...")
    system = med_prompts['specialist_system']
    user = f"VERIFIED CONTEXT:\n{state['final_context']}\n\nINPUT: {state['query']}"

    prompt = format_gemma_prompt(system, user, activate_thinking=True)
    res = gemma_model(prompt, max_tokens=1024, stop=["<turn|>"])['choices'][0]['text'].strip()

    return {"logic": re.sub(r'<\|channel>.*?<channel\|>', '', res, flags=re.DOTALL).strip()}


def reviewer_node(state: GraphState):
    print("⚖️ [Node 6] Reviewer: Medical Accuracy Audit...")
    system = med_prompts['reviewer_system']
    user = f"Patient: {state['query']}\nLogic: {state['logic']}"

    prompt = format_gemma_prompt(system, user)
    res = gemma_model(prompt, max_tokens=512, stop=["<turn|>"])['choices'][0]['text'].strip()
    return {"review": res, "is_valid": res.upper().startswith("YES"), "iterations": state.get("iterations", 1) + 1}


# 5. GRAPH CONSTRUCTION
# builder = StateGraph(GraphState)
# builder.add_node("extract", extract_node)
# builder.add_node("librarian", retrieve_and_judge_node)
# builder.add_node("analyze", specialist_node)
# builder.add_node("review", reviewer_node)
#
# builder.set_entry_point("extract")
# builder.add_edge("extract", "librarian")
# builder.add_edge("librarian", "analyze")
# builder.add_edge("analyze", "review")
# 5. GRAPH CONSTRUCTION
builder = StateGraph(GraphState)
builder.add_node("extract", extract_node)
# Ensure this points to the new 'retrieve_and_rerank_node'
builder.add_node("librarian", retrieve_and_rerank_node)
builder.add_node("analyze", specialist_node)
builder.add_node("review", reviewer_node)

builder.set_entry_point("extract")
builder.add_edge("extract", "librarian")
builder.add_edge("librarian", "analyze")
builder.add_edge("analyze", "review")
# ... (rest of the conditional edges)

builder.add_conditional_edges("review", lambda x: END if x["is_valid"] or x["iterations"] >= 3 else "analyze")

medibuddy = builder.compile()

# 6. EXECUTION
if __name__ == "__main__":
    query = "I’ve been having a burning feeling in my chest after meals, but sometimes it feels like pressure.I occasionally feel short of breath and a bit dizzy when this happens.It gets worse when I lie down or after heavy food.Sometimes my heart feels like it’s beating fast and I get anxious."
    results = medibuddy.invoke({"query": query, "iterations": 1, "is_valid": True})
    print(f"\nREASONING:\n{results['logic']}\n\nVERDICT: {results['review']}")