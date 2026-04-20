import os
import json
from mlx_lm import load, generate


class TriageNurseAgent:
    def __init__(self, models_dir="/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models"):
        """
        Initializes the Triage Nurse using local MLX weights from the absolute path.
        Replaces the old llama_cpp implementation to stay under the 5GB Mac RAM limit.
        """
        self.model_path = os.path.join(models_dir, "Qwen2.5-1.5B-Instruct-4bit")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"❌ Local model not found at {self.model_path}")

        print(f"Loading Triage Nurse from: {self.model_path}")
        self.model, self.tokenizer = load(self.model_path)
        print("✅ Triage Nurse Live: Ready for Symptom Extraction")

    def extract_symptoms(self, raw_symptoms: str) -> list:
        """
        Extracts symptoms from unstructured text and normalizes them into a JSON list.
        """
        # PORTED LOGIC: Your original "Somatic Mapping" prompt, upgraded for JSON output
        system_prompt = (
            "You are a medical triage assistant. Your task is to extract clinical symptoms "
            "from the user's input and list them as standardized medical terms. "
            "Do not offer a diagnosis.\n"
            "CRITICAL RULE: Return EXACTLY a JSON list of strings (e.g., [\"Headache\", \"Fever\"]). "
            "Do not return a comma-separated text string. Do not include markdown formatting or explanations."
        )

        # Dynamically format the prompt for Qwen (replaces the hardcoded <|system|> tags)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": raw_symptoms}
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Generate using the corrected 'temperature' argument
        output = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=1024
        )

        # Clean the output payload
        cleaned_output = output.strip().replace("```json", "").replace("```", "").strip()

        try:
            # Try to parse it as the requested JSON list
            symptoms_list = json.loads(cleaned_output)
            if not isinstance(symptoms_list, list):
                symptoms_list = [str(symptoms_list)]
            return symptoms_list
        except json.JSONDecodeError:
            print(f"⚠️ JSON Parse Error. Attempting fallback comma-split. Raw output:\n{output}")
            # Fallback just in case it disobeys and gives your old comma-separated format
            return [s.strip() for s in cleaned_output.split(",") if s.strip()]


# --- Local Testing Block ---
if __name__ == "__main__":
    nurse = TriageNurseAgent()
    sample_note = "Patient presents with a severe throbbing in their head, a temp of 101.2, and says their chest feels tight."

    print("\nProcessing Patient Note...")
    symptoms = nurse.extract_symptoms(sample_note)

    print("\n--- Extracted Payload ---")
    print(type(symptoms))
    print(symptoms)