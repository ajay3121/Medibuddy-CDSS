from mlx_lm import generate


class SafetyAuditorAgent:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        print("✅ Safety Auditor Live: Sharing Specialist's Model Backbone (0MB extra RAM)")

    def verify(self, diagnosis: str, evidence: str) -> str:
        """
        Cross-references the Specialist's diagnosis against the strictly retrieved evidence.
        """
        system_prompt = (
            "You are a strict text-matching Safety Auditor. You are NOT a doctor. "
            "Your ONLY job is to verify if the Specific Diagnosis is explicitly mentioned in the Evidence Text.\n\n"
            "CRITICAL RULES:\n"
            "1. You must ONLY compare the Diagnosis to the Evidence.\n"
            "2. If the Diagnosis names a specific disease or condition that is NOT written in the Evidence Text, you MUST output: [HALLUCINATION DETECTED].\n"
            "3. If the condition IS explicitly written in the Evidence Text, output: [VERIFIED SAFE].\n"
            "4. Provide exactly ONE short sentence explaining your ruling."
        )

        # THE FIX: Strip out the Specialist's internal monologue so it doesn't confuse the Auditor
        if "</think>" in diagnosis:
            clean_diagnosis = diagnosis.split("</think>")[-1].strip()
        else:
            clean_diagnosis = diagnosis.strip()

        audit_case = (
            f"--- EVIDENCE TEXT ---\n{evidence}\n\n"
            f"--- DIAGNOSIS ---\n{clean_diagnosis}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": audit_case}
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=1024  # Lower max_tokens since the Auditor should be brief
        )

        return response