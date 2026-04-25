from .metrics import Timer

class MockGenerator:
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, metrics):
        metrics.prompt_tokens = len(prompt.split())
        with Timer() as t:
            answer = "unknown"
        metrics.t_generate += t.elapsed
        metrics.output_tokens = len(answer.split())
        return answer


class HFSeq2SeqGenerator:
    def __init__(self, model_name: str = "google/flan-t5-small", device: str = "cpu"):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.device = device
        if device != "cpu":
            self.model = self.model.to(device)

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, metrics):
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        metrics.prompt_tokens = int(inputs["input_ids"].shape[-1])

        with Timer() as t:
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,      # 先关掉采样，保证稳定
                num_beams=1,          # 保守设置
                early_stopping=True
            )
        metrics.t_generate += t.elapsed
        metrics.output_tokens = int(outputs.shape[-1])

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)