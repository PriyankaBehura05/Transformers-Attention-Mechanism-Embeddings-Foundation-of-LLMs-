from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Store 50 documents
documents = [
    "Python is a popular programming language.",
    "Machine learning enables computers to learn from data.",
    "Deep learning uses neural networks with multiple layers.",
    "Transformers are the foundation of modern LLMs.",
    "ChatGPT is powered by transformer architecture.",
    "Artificial Intelligence is transforming industries.",
    "Natural Language Processing helps machines understand text.",
    "Cloud computing provides scalable infrastructure.",
    "Databases store and manage application data.",
    "Data science combines statistics and programming.",
    "TensorFlow is a popular deep learning framework.",
    "PyTorch is widely used for AI research.",
    "BERT is a transformer-based language model.",
    "GPT models generate human-like text.",
    "Embeddings convert text into numerical vectors.",
    "Semantic search understands meaning rather than keywords.",
    "Vector databases store embeddings efficiently.",
    "FAISS is used for similarity search.",
    "Pinecone is a managed vector database.",
    "ChromaDB is used in many RAG applications.",
    "RAG combines retrieval and generation.",
    "Tokenization splits text into smaller units.",
    "Attention helps models focus on important words.",
    "Multi-head attention captures different relationships.",
    "Self-attention allows words to interact.",
    "Neural networks learn patterns from data.",
    "Supervised learning uses labeled datasets.",
    "Unsupervised learning finds hidden patterns.",
    "Reinforcement learning learns through rewards.",
    "Computer vision helps machines understand images.",
    "Speech recognition converts audio into text.",
    "Machine translation converts one language to another.",
    "Recommendation systems suggest relevant items.",
    "Data preprocessing improves model performance.",
    "Feature engineering extracts useful information.",
    "Large Language Models are trained on massive datasets.",
    "Prompt engineering improves AI responses.",
    "Fine-tuning adapts models to specific tasks.",
    "Open-source models are widely available.",
    "LLaMA is a family of language models.",
    "DeepSeek is an open-source AI model.",
    "Model evaluation measures performance.",
    "Precision and recall are evaluation metrics.",
    "Gradient descent optimizes neural networks.",
    "Epochs represent complete training cycles.",
    "Batch size determines samples processed together.",
    "Learning rate controls optimization speed.",
    "Loss functions measure prediction errors.",
    "Generative AI creates new content.",
    "AI assistants help automate tasks."
]

# Generate embeddings
print("Generating document embeddings...")
document_embeddings = model.encode(documents)

print(f"Total Documents Stored: {len(documents)}")
print(f"Embedding Dimension: {document_embeddings.shape[1]}")


def semantic_search(query, top_k=5):
    """
    Perform semantic search and return top matching documents.
    """

    # Generate query embedding
    query_embedding = model.encode([query])

    # Calculate similarity scores
    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Sort by highest similarity
    top_indices = np.argsort(scores)[::-1][:top_k]

    print("\n" + "=" * 60)
    print("SEARCH RESULTS")
    print("=" * 60)
    print(f"Query: {query}\n")

    for rank, idx in enumerate(top_indices, start=1):
        print(f"{rank}. {documents[idx]}")
        print(f"   Similarity Score: {scores[idx]:.4f}\n")


# Interactive search loop
while True:
    query = input("\nEnter your query (or type 'exit'): ")

    if query.lower() == "exit":
        print("Exiting search tool...")
        break

    semantic_search(query)