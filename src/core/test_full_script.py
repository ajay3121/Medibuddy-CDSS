import os
import sys
import asyncio

# 1. SET PROJECT ROOT
# This ensures that 'src.core.agents.main' can be found
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# 2. LOAD THE COMPILED AGENT GRAPH
try:
    # Importing the compiled graph from your main agent logic
    from src.core.agents.main import graph

    print("✅ Medibuddy Engine: Online and Connected to Knowledge Base.")
except ImportError as e:
    print(f"❌ Critical Error: Could not load the agent graph. {e}")
    sys.exit(1)


async def start_diagnostic_session():
    print("\n" + "=" * 50)
    print("🏥 MEDIBUDDY CLINICAL DIAGNOSTIC SESSION")
    print("=" * 50)

    # The Input for your Agents (This triggers the Librarian to search your DB)
    case_data = {
        "symptoms": ["excessive thirst", "frequent urination", "blurred vision"],
        "vitals": {"age": 55, "bmi": 32, "blood_pressure": "145/90"},
        "knowledge_evidence": [],  # Librarian will populate this from ChromaDB
        "diagnosis": "",  # Specialist will populate this
        "iteration_count": 0
    }

    print(f"📝 Initial Patient Presentation: {case_data['symptoms']}")
    print("⚙️  Agents are processing clinical data...")

    # 3. STREAM THE AGENT WORKFLOW
    async for event in graph.astream(case_data):
        for agent_node, output in event.items():
            print(f"\n▶️  ACTIVE AGENT: {agent_node.upper()}")

            # If the Librarian found data in your newly embedded DB:
            if "knowledge_evidence" in output and output["knowledge_evidence"]:
                print(f"📚 Librarian: Retrieved {len(output['knowledge_evidence'])} textbook references.")
                # Show the first snippet to verify the RAG is working
                print(f"📖 Reference Snippet: {output['knowledge_evidence'][0][:150]}...")

            # If the Specialist has finished reasoning:
            if "diagnosis" in output and output["diagnosis"]:
                print("🩺 Specialist: Diagnosis and Reasoning finalized.")
                print(f"\n📋 FINAL REPORT:\n{output['diagnosis']}")


if __name__ == "__main__":
    # Prevent Mac from sleeping during GPU inference
    os.system('caffeinate -i &')

    try:
        asyncio.run(start_diagnostic_session())
    except KeyboardInterrupt:
        print("\n🛑 Session terminated by user.")