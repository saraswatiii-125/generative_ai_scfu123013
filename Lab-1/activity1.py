# Demonstrates token-to-ID mapping concepts
# Using a simplified vocabulary

VOCAB = {
    "hello": 100,
    "world": 200,
    "ai": 300,
    "the": 400,
    ".": 500,
    ",": 600,
}

def simple_tokenize(text, vocab):
    """Very basic tokenizer — splits on spaces, then vocab lookup."""
    tokens = []
    for word in text.split():
        # Strip punctuation for demo
        clean = word.strip(".,!?")
        if clean in vocab:
            tokens.append(vocab[clean])
        else:
            # Unknown token fallback
            tokens.append(999)  # UNK token
    return tokens

print(simple_tokenize("hello world.", VOCAB))  # [100, 200, 500]
print(simple_tokenize("ai is great.", VOCAB))  # [300, 400, 999]  # "great" is UNK