
import requests
import time

url = "http://localhost:11434/api/generate"

model = "tinyllama"

prompt = "Explain what a Large Language Model is."

print("Running TinyLlama using Ollama...\n")

for tokens in [20, 50, 100]:

    start = time.time()

    response = requests.post(
        url,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": tokens
            }
        }
    )

    result = response.json()

    elapsed = time.time() - start

    print("\nMaximum Tokens:", tokens)
    print("Generated Tokens:", result["eval_count"])
    print("Execution Time:", round(elapsed, 2), "seconds")
    print("Output:", result["response"])

print("\nActivity 3 Completed Successfully!")
