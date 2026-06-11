from transformers import AutoTokenizer

# Load Hugging Face tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Sample texts
short_sentence = "Artificial Intelligence is amazing."

long_paragraph = """
Artificial Intelligence is transforming industries across the world.
It is used in healthcare, finance, education, transportation,
and many other domains to automate tasks and improve efficiency.
"""

programming_code = """
def add(a, b):
    return a + b

result = add(10, 20)
print(result)
"""

texts = {
    "Short Sentence": short_sentence,
    "Long Paragraph": long_paragraph,
    "Programming Code": programming_code
}

for category, text in texts.items():
    print("\n" + "=" * 60)
    print(category)
    print("=" * 60)

    # Convert text to tokens
    tokens = tokenizer.tokenize(text)

    # Convert tokens to IDs
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    # Decode IDs back to text
    decoded_text = tokenizer.decode(token_ids)

    print("\nOriginal Text:")
    print(text)

    print("\nTokens:")
    print(tokens)

    print("\nToken IDs:")
    print(token_ids)

    print("\nDecoded Text:")
    print(decoded_text)

    print("\nToken Count:", len(tokens))