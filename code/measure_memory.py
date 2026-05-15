#!/usr/bin/env python3
"""
Measure peak memory after loading each model.
Loads model, runs one short inference, reports peak GPU memory.
"""
import sys
import mlx.core as mx
from mlx_lm import load, generate

MODELS = [
    'mlx-community/medgemma-1.5-4b-it-4bit',
    'mlx-community/medgemma-1.5-4b-it-8bit',
    'mlx-community/medgemma-1.5-4b-it-bf16',
    'mlx-community/gemma-3-12b-it-8bit',
    'mlx-community/Qwen3-14B-8bit',
    'mlx-community/Llama-3.3-70B-Instruct-4bit',
]

# Read model from CLI argument (one at a time to avoid OOM)
if len(sys.argv) < 2:
    print("Usage: python measure_memory.py <model_id>")
    print("Available models:")
    for m in MODELS:
        print(f"  {m}")
    sys.exit(1)

model_id = sys.argv[1]

mx.reset_peak_memory()
print(f"Loading: {model_id}")
model, tokenizer = load(model_id)

# Short test inference to allocate KV cache
prompt = "Hello, how are you?"
messages = [{"role": "user", "content": prompt}]
try:
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
except:
    formatted = prompt

_ = generate(model, tokenizer, prompt=formatted, max_tokens=50, verbose=False)
peak_gb = mx.get_peak_memory() / (1024**3)

print(f"\n  Peak memory: {peak_gb:.2f} GB")
