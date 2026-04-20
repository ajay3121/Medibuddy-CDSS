import os
from mlx_lm import load, generate


class SpecialistAgent:
    def __init__(self, models_dir="/Users/ajay/Documents/tagoreProject/HealthXGpt_1/models"):
        """
        Initializes the Diagnostic Specialist using the local DeepSeek-R1 reasoning model.
        """
        self.model_path = os.path.join(models_dir, "DeepSeek-R1-Distill-Qwen-1.5B-4bit")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"❌ Local model not found at {self.model_path}")

        print(f"Loading Specialist from: {self.model_path}")
        self.model, self.tokenizer = load(self.model_path)
        print("✅ Specialist Live: Ready for Diagnostic Reasoning")

    def diagnose(self, symptoms: list, labs: dict, evidence: str) -> str:
        """
        Synthesizes patient data and clinical evidence to provide a reasoned diagnosis.
        """
        system_prompt = (
            "You are an expert Chief Medical Officer. Your job is to analyze the patient's "
            "symptoms and lab results, cross-reference them strictly with the provided "
            "StatPearls clinical evidence, and provide a Differential Diagnosis.\n\n"
            "CRITICAL RULES:\n"
            "1. Temperature is always measured in Fahrenheit (Normal is ~98.6°F). 100.4°F+ is a fever.\n"
            "2. Blood Pressure is formatted as Systolic/Diastolic (Normal is ~120/80).\n"
            "3. Explain your reasoning step-by-step, but be concise.\n"
            "4. DO NOT repeat sentences or logic. Once you reach a conclusion, output the final diagnosis and STOP.\n"
            "5. Base your final diagnosis ONLY on the provided StatPearls evidence."
        )

        patient_case = (
            f"--- PATIENT DATA ---\n"
            f"Symptoms: {', '.join(symptoms)}\n"
            f"Vitals/Labs: {labs}\n\n"
            f"--- CLINICAL EVIDENCE (StatPearls) ---\n"
            f"{evidence}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": patient_case}
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Increased to 2048 to allow DeepSeek to finish its internal monologue
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=2048
        )

        return response


# --- Local Testing Block ---
if __name__ == "__main__":
    specialist = SpecialistAgent()

    # 1. Simulated output from Triage Nurse
    mock_symptoms = ["Headache", "Fever", "Chest tightness"]

    # 2. Simulated output from Lab Tech
    mock_labs = {"Temperature": "101.2", "BP": "140/90"}

    # 3. Simulated output from Medical Librarian (VectorEngine)
    mock_evidence = (
        "Fever originating from nearly any source can manifest with headache. "
        "Conditions like pneumonia may also present with headaches, fever, and chest tightness "
        "when breathing deeply. Tachycardia and elevated blood pressure can be secondary to the infectious process."
    )

    print("\nSynthesizing Case Data...")
    diagnosis = specialist.diagnose(mock_symptoms, mock_labs, mock_evidence)

    print("\n--- Diagnostic Report ---")
    print(diagnosis)