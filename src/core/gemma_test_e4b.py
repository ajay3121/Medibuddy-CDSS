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

print("⏳ Initializing Medibuddy Gemma-4 (E4B) Unified Agent...")

# Load prompts
with open(os.path.join(CORE_DIR, "prompts.json"), "r") as f:
    med_prompts = json.load(f)

# Optimized Embedding Model (300M)
embedder = SentenceTransformer(os.path.join(MODELS_DIR, "embeddinggemma-300m-medical"), device="cpu")

# UNIFIED GEMMA-4 E4B MODEL
# n_ctx=4096 is the sweet spot for 8GB RAM.
# It provides enough room for RAG context without triggering massive swap.
gemma_model = Llama(
    model_path=os.path.join(MODELS_DIR, "google_gemma-4-E4B-it-Q4_K_M.gguf"),
    n_ctx=4096,
    verbose=False,
    n_threads=6  # M2 Air has 8 cores; 6 is optimal for background overhead
)

active_client = chromadb.PersistentClient(path=os.path.join(ROOT_DIR, "chroma_db"))
legacy_client = chromadb.PersistentClient(path=LEGACY_DB_PATH)


# 2. STATE DEFINITION
class GraphState(TypedDict):
    query: str
    symptoms: str
    ground_truth: str
    past_cases: str
    final_context: str
    logic: str
    review: str
    is_valid: bool
    iterations: int
    search_query: str


# 3. HELPER: GEMMA-4 PROMPT WRAPPER
def format_gemma_prompt(system_msg, user_msg, activate_thinking=False):
    """Uses the specific Gemma-4 turn-based tokens and thinking channel."""
    think_token = "<|think|>" if activate_thinking else ""
    return (
        f"<|turn|>system\n{think_token}{system_msg}<turn|>\n"
        f"<|turn|>user\n{user_msg}<turn|>\n"
        f"<|turn|>model\n"
    )

def ensure_list(val):
    if isinstance(val, list):
        return [str(i) for i in val]
    if isinstance(val, str):
        return [val]
    return []

# 4. NODES
def extract_node(state: GraphState):
    print("🔍 [Node 1] Structured Extractor (Gemma-4)...")

    # We use 'Thinking Mode' here to ensure high JSON precision
    system_prompt = "You are a medical data parser. Output ONLY a valid JSON object. No conversational text."
    user_prompt = f"Categorize this query into symptoms, vitals, and demographics: {state['query']}"

    prompt = format_gemma_prompt(system_prompt, user_prompt, activate_thinking=True)

    # Pre-filling the JSON brace is a great optimization for small models
    prompt += "{"

    res = gemma_model(prompt, max_tokens=256, stop=["<turn|>"])['choices'][0]['text'].strip()
    full_res = "{" + res

    try:
        clean_json = re.search(r'\{.*\}', full_res, re.DOTALL).group(0)
        data = json.loads(clean_json)
    except:
        data = {"symptoms": [state['query']], "vitals": [], "demographics": []}

    vitals = ensure_list(data.get('vitals', []))
    symptoms = ensure_list(data.get('symptoms', []))
    demographics = ensure_list(data.get('demographics', []))

    search_token = f"{', '.join(vitals)}. {', '.join(symptoms)}. {', '.join(demographics)}"

    return {
        "symptoms": json.dumps(data),
        "search_query": search_token.strip(". ")
    }


def retrieve_truth_node(state: GraphState):
    print("📚 [Node 2] Librarian: Fetching Ground Truth...")
    # Using the specialized prompt name for the 300M Gemma Embedder
    q_vec = embedder.encode(state['search_query']).tolist()

    know_res = active_client.get_collection("verified_knowledge").query(query_embeddings=[q_vec], n_results=1)
    stat_res = legacy_client.get_collection("statpearls_medical").query(query_embeddings=[q_vec], n_results=1)

    truth = f"[TEXTBOOK]: {know_res['documents'][0][0][:600]}\n[STATPEARLS]: {stat_res['documents'][0][0][:600]}"
    return {"ground_truth": truth}


def retrieve_experience_node(state: GraphState):
    print("📂 [Node 3] Librarian: Fetching Clinical Experience...")
    q_vec = embedder.encode(state['search_query']).tolist()

    case_res = active_client.get_collection("clinical_experience").query(query_embeddings=[q_vec], n_results=1)
    cot_res = active_client.get_collection("reasoning_paths").query(query_embeddings=[q_vec], n_results=1)

    exp = f"[CASE HISTORY]: {case_res['documents'][0][0][:600]}\n[LOGIC PATH]: {cot_res['documents'][0][0][:600]}"
    return {"past_cases": exp}


def fact_check_node(state: GraphState):
    print("🛡️ [Node 4] Fact-Checker: Auditing Experience...")

    system = med_prompts['fact_checker_system']
    user = f"[TEXTBOOK TRUTH]:\n{state['ground_truth']}\n\n[PAST CASE]:\n{state['past_cases']}"

    prompt = format_gemma_prompt(system, user)
    res = gemma_model(prompt, max_tokens=10, stop=["<turn|>"])['choices'][0]['text'].strip().upper()

    final_context = state['ground_truth']
    if "KEEP" in res:
        print("   ✅ ACTION: Merging verified context.")
        final_context += "\n" + state['past_cases']
    else:
        print("   🧹 ACTION: Purging outlier case.")

    return {"final_context": final_context}


def specialist_node(state: GraphState):
    print(f"🧠 [Node 5] Specialist: Differential Diagnosis (Attempt {state.get('iterations', 1)})...")

    feedback = f"\n\nCRITICAL FIX: {state.get('review')}" if not state.get("is_valid", True) else ""

    system = med_prompts['specialist_system']
    user = f"VERIFIED CONTEXT: {state['final_context']}\nPATIENT: {state['query']}\nDATA BUCKETS: {state['symptoms']}{feedback}"

    # We turn on Thinking Mode for the actual diagnosis to increase parity with Gemini
    prompt = format_gemma_prompt(system, user, activate_thinking=True)

    res = gemma_model(prompt, max_tokens=1024, stop=["<turn|>"])['choices'][0]['text'].strip()

    # Post-process: Remove the thought channel text from the final reasoning block
    clean_logic = re.sub(r'<\|channel>.*?<channel\|>', '', res, flags=re.DOTALL).strip()

    return {"logic": clean_logic}


def reviewer_node(state: GraphState):
    print("⚖️ [Node 6] Reviewer: Medical Accuracy Audit...")

    system = med_prompts['reviewer_system']
    user = f"Original Query: {state['query']}\nProposed Logic: {state['logic']}"

    prompt = format_gemma_prompt(system, user)
    res = gemma_model(prompt, max_tokens=256, stop=["<turn|>"])['choices'][0]['text'].strip()

    is_valid = res.upper().startswith("YES")
    if not is_valid:
        print(f"   ❌ REJECTED: {res}")

    return {"review": res, "is_valid": is_valid, "iterations": state.get("iterations", 1) + 1}


# 5. GRAPH CONSTRUCTION
builder = StateGraph(GraphState)
builder.add_node("extract", extract_node)
builder.add_node("retrieve_truth", retrieve_truth_node)
builder.add_node("retrieve_exp", retrieve_experience_node)
builder.add_node("fact_check", fact_check_node)
builder.add_node("analyze", specialist_node)
builder.add_node("review", reviewer_node)

builder.set_entry_point("extract")
builder.add_edge("extract", "retrieve_truth")
builder.add_edge("retrieve_truth", "retrieve_exp")
builder.add_edge("retrieve_exp", "fact_check")
builder.add_edge("fact_check", "analyze")
builder.add_edge("analyze", "review")

builder.add_conditional_edges(
    "review",
    lambda x: END if x["is_valid"] or x["iterations"] >= 3 else "analyze"
)

medibuddy = builder.compile()

# 6. EXECUTION
if __name__ == "__main__":
    test_query = "i am having severe body pains and headache my body temperature is 100 f, i am feeling chilly"

    initial_state = {
        "query": test_query,
        "iterations": 1,
        "is_valid": True
    }

    results = medibuddy.invoke(initial_state)

    print("\n" + "=" * 80)
    print("🏥 MEDIBUDDY FINAL CLINICAL REPORT (GEMMA-4 UNIFIED ENGINE)")
    print("=" * 80)
    print(f"CATEGORIZED DATA: {results['symptoms']}")
    print("-" * 80)
    print(f"REASONING:\n{results['logic']}")
    print("-" * 80)
    print(f"VERDICT: {results['review']}")
    print("=" * 80)