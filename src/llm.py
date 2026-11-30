"""LLM backends with one interface: chat(system, user) -> str and chat_json(system, user) -> dict.

    LocalLLM  Hugging Face model (default Qwen2.5-3B-Instruct) on GPU/CPU, no API key
    ApiLLM    any OpenAI-compatible endpoint (Groq, OpenAI, Ollama, LM Studio)
"""
import json
import re

from . import config

JSON_RULE = "\nRespond with ONE valid JSON object only, no extra text."


class LocalLLM:
    def __init__(self, model_name=config.LOCAL_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None)
        self.model.eval()

    def chat(self, system, user, max_tokens=600):
        import torch
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def chat_json(self, system, user, max_tokens=500):
        return parse_json(self.chat(system + JSON_RULE, user, max_tokens))


class ApiLLM:
    def __init__(self, api_key=None, base_url=None, model=None):
        from openai import OpenAI
        key = api_key or config.LLM_API_KEY
        if not key:
            raise ValueError("No API key. Set GROQ_API_KEY in .env, or use LLM_BACKEND=local.")
        self.model_name = model or config.API_MODEL
        self.client = OpenAI(api_key=key, base_url=base_url or config.LLM_BASE_URL)

    def chat(self, system, user, max_tokens=1200):
        resp = self.client.chat.completions.create(
            model=self.model_name, temperature=0, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return (resp.choices[0].message.content or "").strip()

    def chat_json(self, system, user, max_tokens=1000):
        return parse_json(self.chat(system + JSON_RULE, user, max_tokens))


def get_llm(backend=None, **kw):
    backend = backend or config.LLM_BACKEND
    return ApiLLM(**kw) if backend == "api" else LocalLLM(**({"model_name": kw["model"]} if kw.get("model") else {}))


def parse_json(raw):
    """Models often wrap JSON in ```json fences or add a sentence around it."""
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise
