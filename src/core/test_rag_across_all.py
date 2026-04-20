import os
import json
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

print("⏳ Initializing Medibuddy Information Bottleneck LangGraph...")

with open(os.path.join(CORE_DIR, "prompts.json"), "r") as f:
    med_prompts = json.load(f)

embedder = SentenceTransformer(os.path.join(MODELS_DIR, "embeddinggemma-300m-medical"), device="cpu")
qwen_model = Llama(model_path=os.path.join(MODELS_DIR, "qwen2.5-1.5b-instruct-q4_k_m.gguf"), n_ctx=2048, verbose=False)
specialist = Llama(model_path=os.path.join(MODELS_DIR, "bio-medical-llama-3-2-1b-cot-012025-q8_0.gguf"), n_ctx=2048, verbose=False)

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





# 3. NODES
import re


def extract_node(state: GraphState):
    print("🔍 [Node 1] Structured Extractor: Categorizing Clinical Priors...")

    # 1. STRONGER PROMPT
    prompt = f"""<|im_start|>system
You are a medical data parser. Output ONLY a valid JSON object. No conversational text.
Follow this schema:
{{
  "symptoms": ["list", "of", "complaints"],
  "vitals": ["BP", "HR", "Temp"],
  "demographics": ["age", "gender"]
}}<|im_end|>
<|im_start|>user
{state['query']}<|im_end|>
<|im_start|>assistant\n{{"""  # Prefilling the first bracket forces the model into JSON mode

    res = qwen_model(prompt, max_tokens=150, stop=["<|im_end|>"])['choices'][0]['text'].strip()

    # 2. ADD THE PREFILLED BRACKET BACK
    full_res = "{" + res

    try:
        # Clean the string in case it added triple backticks
        clean_json = re.search(r'\{.*\}', full_res, re.DOTALL).group(0)
        data = json.loads(clean_json)
    except Exception as e:
        print(f"   ⚠️ JSON Parse Failed. Falling back to naive search. Error: {e}")
        # FALLBACK: If JSON fails, we don't want the whole graph to crash.
        # We create a dummy structure using the raw query.
        data = {
            "symptoms": [state['query']],
            "vitals": [],
            "demographics": []
        }

    # 3. BUILD SEARCH TOKEN
    search_token = f"{', '.join(data.get('vitals', []))}. {', '.join(data.get('symptoms', []))}. {', '.join(data.get('demographics', []))}"

    return {
        "symptoms": json.dumps(data),
        "search_query": search_token.strip(". ")
    }


def retrieve_truth_node(state: GraphState):
    print("📚 [Node 2] Librarian (Phase 1): Fetching Ground Truth without Demographic Bias...")
    q_vec = embedder.encode(state['symptoms']).tolist()

    know_res = active_client.get_collection("verified_knowledge").query(query_embeddings=[q_vec], n_results=1)
    stat_res = legacy_client.get_collection("statpearls_medical").query(query_embeddings=[q_vec], n_results=1)

    truth = f"[TEXTBOOK]: {know_res['documents'][0][0][:400]}\n[STATPEARLS]: {stat_res['documents'][0][0][:400]}"
    return {"ground_truth": truth}

def retrieve_experience_node(state: GraphState):
    print("📂 [Node 3] Librarian (Phase 2): Fetching Clinical Experience...")
    q_vec = embedder.encode(state['symptoms']).tolist()

    case_res = active_client.get_collection("clinical_experience").query(query_embeddings=[q_vec], n_results=1)
    cot_res = active_client.get_collection("reasoning_paths").query(query_embeddings=[q_vec], n_results=1)

    exp = f"[CASE HISTORY]: {case_res['documents'][0][0][:400]}\n[LOGIC PATH]: {cot_res['documents'][0][0][:400]}"
    return {"past_cases": exp}

def fact_check_node(state: GraphState):
    print("🛡️ [Node 4] Fact-Checker: Auditing Past Cases against Ground Truth...")
    prompt = f"<|im_start|>system\n{med_prompts['fact_checker_system']}<|im_end|>\n<|im_start|>user\n[TEXTBOOK TRUTH]:\n{state['ground_truth']}\n\n[PAST CASE]:\n{state['past_cases']}<|im_end|>\n<|im_start|>assistant\n"
    res = qwen_model(prompt, max_tokens=10, stop=["<|im_end|>"])['choices'][0]['text'].strip().upper()

    if "DISCARD" in res:
        print("   🧹 ACTION: Purging factually incorrect past case.")
        final_context = state['ground_truth']
    else:
        print("   ✅ ACTION: Past case verified. Context merged.")
        final_context = state['ground_truth'] + "\n" + state['past_cases']

    return {"final_context": final_context}

def specialist_node(state: GraphState):
    print(f"🧠 [Node 5] Specialist: Synthesizing Diagnosis (Attempt {state.get('iterations', 1)})...")
    feedback = f"\n\nREVIEWER FEEDBACK: {state.get('review')}. Fix errors." if not state.get("is_valid", True) else ""

    prompt = f"""<|start_header_id|>system<|end_header_id|>
{med_prompts['specialist_system']}
VERIFIED CONTEXT: {state['final_context']}
PATIENT PRESENTATION: {state['query']}
EXTRACTED SYMPTOMS: {state['symptoms']}{feedback}
Differential Analysis:<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

    res = specialist(prompt, max_tokens=900, stop=["<|eot_id|>"])['choices'][0]['text'].strip()
    return {"logic": res}

def reviewer_node(state: GraphState):
    print("⚖️ [Node 6] Reviewer: Verifying Medical Accuracy...")
    prompt = f"<|im_start|>system\n{med_prompts['reviewer_system']}<|im_end|>\n<|im_start|>user\nOriginal Query: {state['query']}\nLogic: {state['logic']}<|im_end|>\n<|im_start|>assistant\n"
    res = qwen_model(prompt, max_tokens=300, stop=["<|im_end|>"])['choices'][0]['text'].strip()

    # THE BUG FIX: Now it strictly checks if the response starts with YES
    is_valid = res.upper().startswith("YES")

    if not is_valid:
        print(f"   ❌ REJECTED: {res}")

    return {"review": res, "is_valid": is_valid, "iterations": state.get("iterations", 1) + 1}

# 4. GRAPH CONSTRUCTION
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

# 5. EXECUTION
if __name__ == "__main__":
    # NEW TEST QUERY
    query = "i am having severe body pains and headache my body temperature is 100 f, i am feeling chilly"

    initial_state = {
        "query": query,
        "iterations": 2
    }

    results = medibuddy.invoke(initial_state)

    print("\n" + "=" * 70)
    print("📋 MEDIBUDDY FINAL CLINICAL REPORT")
    print("=" * 70)
    print(f"PURE SEARCH TOKEN: {results['symptoms']}")
    print("-" * 70)
    print(f"REASONING:\n{results['logic']}")
    print("-" * 70)
    print(f"VERDICT: {results['review']}")
    print("=" * 70)