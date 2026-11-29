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
    "Python is used for software development.",
    "Machine learning helps computers learn from data.",
    "Deep learning uses neural networks.",
    "Football is a popular international sport.",
    "Artificial intelligence is transforming technology.",
]

# User search query
query = "How do computers learn using data?"
# query = "Which sport is popular around the world?"


# 1. Generate document embeddings
document_vectors = embeddings.embed_documents(documents)

# 2. Generate query embedding
query_vector = embeddings.embed_query(query)

# 3. Calculate similarity
scores = cosine_similarity([query_vector], document_vectors)[0]


# print()
# print("Scores : ", scores)
# print()


# 4. Display similarity scores
print("\n--- SIMILARITY SEARCH RESULTS ---")

for index, score in enumerate(scores):
    print(f"\nDocument: {documents[index]}")
    print(f"Similarity Score: {score:.4f}")


# 5. Rank documents
# sorted() - Ranks documents in order
# reverse=True - Places highest scores first / descending order
ranked_results = sorted(zip(documents, scores), key=lambda item: item[1], reverse=True)

print("\n--- RANKED RESULTS ---")

for rank, (document, score) in enumerate(ranked_results, start=1):
    print(f"{rank}. {document}")
    print(f"   Score: {score:.4f}")
