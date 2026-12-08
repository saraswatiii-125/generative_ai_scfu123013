import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

chat_completion = client.chat.completions.create(
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a poem about spring."},
    ],
    model="openai/gpt-oss-20b",
    temperature=0.7,
    max_tokens=100,
)

print(chat_completion.choices[0].message.content)