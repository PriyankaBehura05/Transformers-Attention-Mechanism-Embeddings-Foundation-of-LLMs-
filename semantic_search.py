from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load pre-trained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Dataset
documents = [
    "Python is used for AI development",
    "Machine learning helps computers learn patterns",
    "Transformers power modern LLMs",
    "Cloud computing provides scalable infrastructure",
    "Databases store application data"
]

# Generate embeddings for documents
document_embeddings = model.encode(documents)

print("Document embeddings generated successfully!")
print("Number of documents:", len(documents))
print("Embedding dimension:", document_embeddings.shape[1])

# Accept user query
query = input("\nEnter your query: ")

# Generate query embedding
query_embedding = model.encode([query])

# Calculate cosine similarity
similarity_scores = cosine_similarity(
    query_embedding,
    document_embeddings
)[0]

# Get indices of top 3 results
top_indices = np.argsort(similarity_scores)[::-1][:3]

# Display results
print("\nTop 3 Relevant Documents:\n")

for rank, index in enumerate(top_indices, start=1):
    print(f"{rank}. {documents[index]}")
    print(f"   Similarity Score: {similarity_scores[index]:.4f}\n")