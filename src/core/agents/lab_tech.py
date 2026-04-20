import os
import json
from mlx_lm import load, generate


class LabTechAgent:
    def __init__(self, models_dir="/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models"):
        """
        Initializes the Lab Tech using the same local Qwen model as the Nurse.
        """
        self.model_path = os.path.join(models_dir, "Qwen2.5-1.5B-Instruct-4bit")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"❌ Local model not found at {self.model_path}")

        print(f"Loading Lab Tech from: {self.model_path}")
        # Note: In the final LangGraph, we will pass the already-loaded model
        # object here to save RAM, but for local testing, we load it.
        self.model, self.tokenizer = load(self.model_path)
        print("✅ Lab Tech Live: Ready for Vitals & Lab Parsing")

    def extract_labs(self, patient_note: str) -> dict:
        """
        Extracts numerical vitals and lab results and formats them as a JSON dictionary.
        """
        system_prompt = (
            "You are an expert clinical lab technician. Your sole responsibility is to extract "
            "numerical vitals and lab results from the provided patient note.\n"
            "Rules:\n"
            "1. Extract ONLY numerical values and their associated metric (e.g., Temperature, Blood Pressure, Heart Rate).\n"
            "2. Ignore general symptoms (like 'headache' or 'pain').\n"
            "3. Output EXACTLY a JSON dictionary where the key is the vital/lab name and the value is the reading.\n"
            "4. If no numerical vitals or labs are present, output an empty JSON dictionary: {}\n"
            "5. Do not include markdown formatting or conversational text."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Patient Note: {patient_note}"}
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=1024
        )

        cleaned_response = response.strip().replace("```json", "").replace("```", "").strip()

        try:
            lab_dict = json.loads(cleaned_response)
            if not isinstance(lab_dict, dict):
                return {}  # Failsafe
            return lab_dict
        except json.JSONDecodeError:
            print(f"⚠️ Parsing Error: Could not decode JSON. Raw output:\n{response}")
            return {}


# --- Local Testing Block ---
if __name__ == "__main__":
    tech = LabTechAgent()
    sample_note = "Patient presents with a severe throbbing in their head, a temp of 101.2, BP is 140/90, and says their chest feels tight."

    print("\nProcessing Patient Note for Labs/Vitals...")
    labs = tech.extract_labs(sample_note)

    print("\n--- Extracted Lab Payload ---")
    print(labs)