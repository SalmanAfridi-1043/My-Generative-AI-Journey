from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import os

load_dotenv()

# Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


# Sample documents
documents = [
    "Python is a popular programming language.",
    "Machine learning allows computers to learn from data.",
    "Deep learning uses neural networks.",
    "Football is played around the world.",
    "Artificial intelligence is transforming technology.",
    "JavaScript is used for web development.",
    "Data science involves analyzing large datasets.",
    "Basketball is a popular international sport.",
]

# Search query
query = "How do computers learn and become intelligent?"
# query = "Which sport is internationally popular?"


# Generate embeddings
document_vectors = embeddings.embed_documents(documents)
query_vector = embeddings.embed_query(query)


# Calculate similarity scores
scores = cosine_similarity([query_vector], document_vectors)[0]


# Combine documents and scores together in a list for convience
results = list(zip(documents, scores))

# Sort by highest similarity
results.sort(key=lambda item: item[1], reverse=True)


# print()
# print("Document vectors", document_vectors[:5])
# print()
# print("query vector", query_vector)
# print()
# print("Score : ", scores)
# print()
# print("Results ", results)
# print()


# --------------------------------
# TOP-K SEARCH FUNCTION
# --------------------------------


def top_k_search(results, k):

    print(f"\n--- TOP {k} RESULTS ---")

    top_results = results[:k]

    for rank, (document, score) in enumerate(top_results, start=1):
        print(f"\nRank: {rank}")
        print(f"Document: {document}")
        print(f"Similarity Score: {score:.4f}")


# Test different K values

top_k_search(results, 2)

top_k_search(results, 3)

top_k_search(results, 5)

top_k_search(results, 1)
