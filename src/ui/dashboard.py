import sys
import os

# This adds the 'src' directory to the Python path automatically
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from core.agents.triage_agent import TriageAgent
from core.vector_engine import VectorEngine

# This is the "Production" way to keep the models in RAM
@st.cache_resource
def load_system():
    # Reuse your existing downloaded model
    MODEL_PATH = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models/Phi-3-mini-4k-instruct-q4.gguf"
    return TriageAgent(MODEL_PATH), VectorEngine()

agent, engine = load_system()

st.title("🩺 HealthXGpt Clinical Portal")

user_input = st.text_input("Enter symptoms (e.g., 'my chest feels tight'):")
use_ai = st.toggle("Enable AI Triage Layer", help="Converts natural language to clinical terms before searching.")

if user_input:
    # Logic for Toggle path
    if use_ai:
        with st.status("🤖 AI Triage in progress...") as status:
            clinical_query = agent.process(user_input)
            st.write(f"**Translated Terms:** {clinical_query}")
            status.update(label="Triage Complete!", state="complete")
        search_target = clinical_query
    else:
        search_target = user_input
        st.caption("🔍 Searching using raw patient input...")

    # Fetch Results
        # Fetch Results
        results = engine.search(search_target)

        st.subheader("📋 Relevant Medical Documentation")

        for i in range(len(results['documents'][0])):
            doc = results['documents'][0][i]
            meta = results['metadatas'][0][i]
            dist = results['distances'][0][i]

            full_title = meta.get('title', 'Unknown Clinical Paper')

            # UI Component: Improved Card Layout
            with st.container():
                st.markdown(f"### 📖 {full_title}")

                # Using st.text_area with a fixed height makes long text scrollable
                # This ensures the 'Full Text' is accessible without a giant wall of text
                st.text_area(
                    label="Full Clinical Content",
                    value=doc,
                    height=300,  # Adjust height as needed
                    key=f"doc_{i}",
                    disabled=True  # Keeps it read-only
                )

                col1, col2 = st.columns(2)
                with col1:
                    st.caption(f"🎯 Relevance: {1 - dist:.4f}")
                with col2:
                    st.caption(f"📂 Source: {meta.get('source', 'StatPearls')}")

                st.divider()