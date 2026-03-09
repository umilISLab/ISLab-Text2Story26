import torch
from transformers import pipeline, BitsAndBytesConfig

class LLMClient:
    def __init__(self, config):
        self.cfg = config.get('llm', {})
        self.model_name = self.cfg.get('model', '').lower()
        self.temperature = self.cfg.get('temperature', 0.1)
        self._init_hf_pipeline()

    def _init_hf_pipeline(self):
        use_4bit = False
        
        if "70b" in self.model_name or "qwen" in self.model_name or "mixtral" in self.model_name:
            use_4bit = True
            print(f"[*] Large model detected ({self.model_name}). Enabling 4-bit quantization.")
        
        elif "8b" in self.model_name:
            use_4bit = False
            print(f"[*] 8B model detected. Using full precision (bfloat16).")

        # Quantization Config
        bnb_config = None
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )

        self.generator = pipeline(
            "text-generation",
            model=self.model_name,
            model_kwargs={
                "quantization_config": bnb_config,
                "dtype": torch.bfloat16,
                "low_cpu_mem_usage": True 
            },
            device_map="auto" 
        )

    def call_llm(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        outputs = self.generator(
            messages, 
            max_new_tokens=1024, 
            temperature=self.temperature,
            pad_token_id=self.generator.tokenizer.eos_token_id
        )
        return outputs[0]["generated_text"][-1]["content"]