from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load a pre-trained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample sentences
sentences = [
    "AI is changing the world.",
    "Artificial Intelligence is transforming industries.",
    "I love playing cricket."
]

# Generate embeddings
embeddings = model.encode(sentences)

# Display embedding dimensions
print("Embedding Vector Dimensions:")
for i, embedding in enumerate(embeddings, start=1):
    print(f"Sentence {i}: {embedding.shape}")

# Calculate cosine similarities
similarity_1_2 = cosine_similarity(
    [embeddings[0]],
    [embeddings[1]]
)[0][0]

similarity_1_3 = cosine_similarity(
    [embeddings[0]],
    [embeddings[2]]
)[0][0]

similarity_2_3 = cosine_similarity(
    [embeddings[1]],
    [embeddings[2]]
)[0][0]

# Display results
print("\nCosine Similarity Scores:")
print(f"Sentence 1 ↔ Sentence 2: {similarity_1_2:.4f}")
print(f"Sentence 1 ↔ Sentence 3: {similarity_1_3:.4f}")
print(f"Sentence 2 ↔ Sentence 3: {similarity_2_3:.4f}")

# Explanation
print("\nExplanation:")
print("Sentence 1 and Sentence 2 have high similarity because both discuss")
print("Artificial Intelligence and its impact on the world or industries.")
print("Sentence 3 talks about cricket, which is a completely different topic.")
print("Therefore, Sentence 1 and Sentence 2 are semantically closer than Sentence 3.")