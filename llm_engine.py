from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer
from config import Config
import torch

class LLMEngine:
    def __init__(self):
        print(f"Initializing Local LLM: {Config.LLM_MODEL_NAME}...")
        try:
            # Check for GPU
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Running on device: {device}")
            
            self.generator = pipeline(
                "text2text-generation",
                model=Config.LLM_MODEL_NAME,
                device=0 if device == "cuda" else -1,
                max_length=512
            )
            print("Local LLM initialized successfully.")
        except Exception as e:
            print(f"Error initializing LLM: {e}")
            print("Falling back to mock mode (for testing without model download).")
            self.generator = None

    def generate_answer(self, prompt: str, max_length: int = 200) -> str:
        if not self.generator:
            return "Mock Answer: This is a placeholder response because the local model failed to load."
        
        try:
            output = self.generator(prompt, max_length=max_length, do_sample=False)
            return output[0]['generated_text']
        except Exception as e:
            return f"Error generating answer: {e}"

    def run_inference(self, prompt: str) -> str:
        """Just an alias for generate_answer to match consistent naming if needed."""
        return self.generate_answer(prompt)
