
# Activity 3: Run an LLM Using Local CPU

import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. Check Device
device = "cuda" if torch.cuda.is_available() else "cpu"

print("GPU Available:", torch.cuda.is_available())
print("Selected Device:", device)

# 2. Load Model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("\nLoading Model...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32
).to(device)

print("Model Loaded Successfully")

# 3. Input Prompt
prompt = "Write a haiku about summer:"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# 4. Generate Output
with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=50
    )

print("\nGenerated Output:")
print(tokenizer.decode(output[0], skip_special_tokens=True))

# 5. Compare Token Lengths
print("\n--- Token Comparison ---")

for tokens in [20, 50, 100]:

    start = time.time()

    with torch.no_grad():
        result = model.generate(
            **inputs,
            max_new_tokens=tokens
        )

    elapsed = time.time() - start

    generated_tokens = result.shape[1] - inputs["input_ids"].shape[1]

    print("\nMaximum Tokens:", tokens)
    print("Actual Tokens:", generated_tokens)
    print("Execution Time:", round(elapsed, 2), "seconds")

    print("Output:")
    print(tokenizer.decode(result[0], skip_special_tokens=True))

# 6. Memory Information
parameters = sum(p.numel() for p in model.parameters())

print("\nModel Parameters:", round(parameters / 1e9, 2), "Billion")

# 7. Final Conclusion
print("\n--- Conclusion ---")

print("""
TinyLlama was successfully executed locally using CPU.

GPU acceleration was unavailable on this laptop.

Smaller quantized models can reduce RAM requirements.

LLMs can run without dedicated GPUs, but CPU inference
is generally slower than GPU inference.
""")
