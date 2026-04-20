import os
import sys
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, START, END

# ==========================================
# PATH RESOLUTION (Crucial for your folder structure)
# ==========================================
# This dynamically finds the HealthXGpt_1 root folder so Python knows where 'src' is
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ==========================================
# IMPORTS (Mapped to your exact screenshot)
# ==========================================
from src.core.agents.triage_agent import TriageNurseAgent  # Your file is triage_agent.py
from src.core.agents.lab_tech import LabTechAgent
from src.core.agents.specialist import SpecialistAgent
from src.core.agents.auditor import SafetyAuditorAgent
from src.core.vector_engine import VectorEngine  # Located one level up in core/


# ==========================================
# 1. Define the Graph State
# ==========================================
class AgentState(TypedDict):
    patient_note: str
    symptoms: List[str]
    labs: Dict[str, str]
    evidence: str
    diagnosis: str
    audit_report: str


# ==========================================
# 2. Initialize the Agents (The "Crew")
# ==========================================
print("Booting up the Medibuddy Multi-Agent System...")
nurse_agent = TriageNurseAgent()
tech_agent = LabTechAgent()
librarian_agent = VectorEngine()
specialist_agent = SpecialistAgent()
auditor_agent = SafetyAuditorAgent(specialist_agent.model, specialist_agent.tokenizer)
print("\n✅ All agents loaded and ready.\n")


# ==========================================
# 3. Define the Nodes (Agent Tasks)
# ==========================================
def triage_node(state: AgentState):
    print("🩺 Nurse is extracting symptoms...")
    symptoms = nurse_agent.extract_symptoms(state["patient_note"])
    return {"symptoms": symptoms}


def lab_node(state: AgentState):
    print("🔬 Lab Tech is parsing vitals...")
    labs = tech_agent.extract_labs(state["patient_note"])
    return {"labs": labs}


def librarian_node(state: AgentState):
    print("📚 Librarian is querying StatPearls for evidence...")
    query = ", ".join(state["symptoms"])
    results = librarian_agent.search(query)

    if results and results['documents']:
        evidence = "\n\n".join(results['documents'][0])
    else:
        evidence = "No relevant clinical evidence found in StatPearls."

    print(f"   ↳ Retrieved: {evidence[:200]}...")
    return {"evidence": evidence}


def specialist_node(state: AgentState):
    print("🧠 Chief Medical Officer is reasoning through the case...")
    diagnosis = specialist_agent.diagnose(
        state["symptoms"],
        state["labs"],
        state["evidence"]
    )
    return {"diagnosis": diagnosis}

def auditor_node(state: AgentState):
    print("🚨 Safety Auditor is reviewing the diagnosis for hallucinations...")
    audit_report = auditor_agent.verify(state["diagnosis"], state["evidence"])
    return {"audit_report": audit_report}

# ==========================================
# 4. Build and Compile the Graph
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("triage", triage_node)
workflow.add_node("labs", lab_node)
workflow.add_node("librarian", librarian_node)
workflow.add_node("specialist", specialist_node)
workflow.add_node("auditor", auditor_node)

# Execution Flow
workflow.add_edge(START, "triage")
workflow.add_edge("triage", "labs")
workflow.add_edge("labs", "librarian")
workflow.add_edge("librarian", "specialist")
workflow.add_edge("specialist", "auditor")  # <-- Changed
workflow.add_edge("auditor", END)

medibuddy_app = workflow.compile()

# ==========================================
# 5. Execution Engine
# ==========================================
if __name__ == "__main__":
    raw_clinical_note = (
        "Patient presents with a severe throbbing in their head, a temp of 101.2, "
        "BP is 140/90, and says their chest feels tight when breathing deeply."
    )

    initial_state = {
        "patient_note": raw_clinical_note,
        "symptoms": [],
        "labs": {},
        "evidence": "",
        "diagnosis": ""
    }

    print("\n" + "=" * 50)
    print("INITIATING MEDIBUDDY PIPELINE")
    print("=" * 50 + "\n")

    final_state = medibuddy_app.invoke(initial_state)

    print("\n" + "=" * 50)
    print("FINAL DIAGNOSTIC REPORT")
    print("=" * 50)
    print(f"\nExtracted Symptoms: {final_state['symptoms']}")
    print(f"Extracted Labs: {final_state['labs']}")
    print("\nReasoning & Diagnosis:")
    print("\nReasoning & Diagnosis:")
    print(final_state['diagnosis'])
    print("\n" + "=" * 50)
    print("SAFETY AUDITOR REVIEW")
    print("=" * 50)
    print(final_state['audit_report'])