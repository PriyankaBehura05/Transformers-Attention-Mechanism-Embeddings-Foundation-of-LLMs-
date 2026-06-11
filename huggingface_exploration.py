from transformers import pipeline

# -----------------------------------
# 1. TEXT CLASSIFICATION
# -----------------------------------

print("=" * 60)
print("TEXT CLASSIFICATION")
print("=" * 60)

classification_model = "distilbert-base-uncased-finetuned-sst-2-english"

classifier = pipeline(
    "sentiment-analysis",
    model=classification_model
)

text = "I love learning Artificial Intelligence."

result = classifier(text)[0]

print("Model Name :", classification_model)
print("Input      :", text)
print("Output     :", result["label"])
print("Confidence :", round(result["score"], 4))


# -----------------------------------
# 2. NAMED ENTITY RECOGNITION (NER)
# -----------------------------------

print("\n" + "=" * 60)
print("NAMED ENTITY RECOGNITION")
print("=" * 60)

ner_model = "dslim/bert-base-NER"

ner = pipeline(
    "ner",
    model=ner_model,
    aggregation_strategy="simple"
)

sentence = "Elon Musk founded SpaceX in California."

entities = ner(sentence)

print("Model Name :", ner_model)
print("Input      :", sentence)

print("\nDetected Entities:")

for entity in entities:
    print(
        f"Entity: {entity['word']}"
        f" | Type: {entity['entity_group']}"
        f" | Confidence: {entity['score']:.4f}"
    )


# -----------------------------------
# 3. TEXT GENERATION
# -----------------------------------

print("\n" + "=" * 60)
print("TEXT GENERATION")
print("=" * 60)

generation_model = "gpt2"

generator = pipeline(
    "text-generation",
    model=generation_model
)

prompt = "The future of AI is"

generated_text = generator(
    prompt,
    max_length=40,
    num_return_sequences=1
)

print("Model Name :", generation_model)
print("Input      :", prompt)
print("Output     :", generated_text[0]["generated_text"])

print("\nNote: GPT-2 does not provide a confidence score for generated text.")