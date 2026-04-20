import os
import sys
import asyncio

# 1. PATH CALIBRATION
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../../"))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# 2. DIRECT AGENT IMPORTS
print("⚙️  Loading Medical AI Agents into 24GB Unified Memory...")
try:
    from src.core.agents.triage_agent import TriageNurseAgent
    from src.core.agents.lab_tech import LabTechAgent
    from src.core.agents.specialist import SpecialistAgent
    from src.core.vector_engine import VectorEngine

    print("✅ All Agent Modules Linked.")
except ImportError as e:
    print(f"❌ Path Error: {e}")
    sys.exit(1)

# 3. INITIALIZE MODELS (The "Brain" Setup)
nurse = TriageNurseAgent()
tech = LabTechAgent()
librarian = VectorEngine()  # Connects to 'verified_knowledge'
specialist = SpecialistAgent()


async def run_diagnostic_flow(patient_note):
    print("\n" + "=" * 60)
    print("🏥 MEDIBUDDY CLINICAL SESSION START")
    print("=" * 60)

    # --- STEP 1: TRIAGE ---
    print("\n[STEP 1] 🩺 Nurse is extracting symptoms...")
    symptoms = nurse.extract_symptoms(patient_note)
    print(f"   ↳ Identified: {symptoms}")

    # --- STEP 2: LAB TECH ---
    print("\n[STEP 2] 🔬 Lab Tech is parsing vitals...")
    vitals = tech.extract_labs(patient_note)
    print(f"   ↳ Vitals/Labs: {vitals}")

    # --- STEP 3: LIBRARIAN (RAG) ---
    print("\n[STEP 3] 📚 Librarian is searching Verified Knowledge Base...")
    search_query = ", ".join(symptoms)
    results = librarian.search(search_query)

    # Extract text from your newly embedded chunks
    evidence = ""
    if results and 'documents' in results and results['documents']:
        evidence = "\n\n".join(results['documents'][0])
        print(f"   ↳ Found {len(results['documents'][0])} clinical references.")
    else:
        evidence = "No specific textbook evidence found for these symptoms."
        print("   ⚠️ No matching references found in DB.")

    # --- STEP 4: SPECIALIST (DEEPSEEK-R1) ---
    print("\n[STEP 4] 🧠 Chief Medical Officer is reasoning...")
    diagnosis = specialist.diagnose(symptoms, vitals, evidence)

    print("\n" + "=" * 60)
    print("📋 FINAL DIAGNOSTIC REPORT")
    print("=" * 60)
    print(diagnosis)
    print("=" * 60)


if __name__ == "__main__":
    # Prevent Mac from sleeping during inference
    os.system('caffeinate -i &')

    # Mock Clinical Note for Testing
    clinical_note = (
        "i am having severe headache and i am parched"
    )

    asyncio.run(run_diagnostic_flow(clinical_note))