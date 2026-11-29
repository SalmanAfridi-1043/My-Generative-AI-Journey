from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_openai import OpenAIEmbeddings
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
    "Artificial intelligence is changing modern technology.",
    "Dogs are friendly domestic animals.",
    "Deep learning is a technique used in artificial intelligence.",
]

query = "How can computers learn automatically?"


# --------------------------------
# 1. KEYWORD SEARCH
# --------------------------------

print("\n--- KEYWORD SEARCH ---")

# Extract/identifies the keywords in a document
# CountVectorizer: Converts text into numerical word-count vectors.
vectorizer = CountVectorizer()

# Use the extracted keywords and generate its vector
document_vectors = vectorizer.fit_transform(documents)

# here, we convert the query to vector so that to find its matching vector
# transform() converts the query using the same vocabulary above.
query_vector = vectorizer.transform([query])

# find similar vectors document then extract the first one with highest matching
# Compares the query vector with every document vector and then, Returns a similarity score for each document ( [0] - shows initial value which is score.).
keyword_scores = cosine_similarity(query_vector, document_vectors)[0]

for index, score in enumerate(keyword_scores):
    print(f"{documents[index]} | Score: {score:.4f}")


# --------------------------------
# 2. SEMANTIC SEARCH
# --------------------------------

print("\n--- SEMANTIC SEARCH ---")

document_embeddings = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)

semantic_scores = cosine_similarity([query_embedding], document_embeddings)[0]

for index, score in enumerate(semantic_scores):
    print(f"{documents[index]} | Score: {score:.4f}")


# --------------------------------
# 3. BEST MATCHES
# --------------------------------

print("\n--- BEST SEMANTIC MATCHES ---")

# argsort() sorts indices by score in ascending order but
# [::-1] reverses the order.
# Now the highest similarity score comes first.
ranked_indices = semantic_scores.argsort()[::-1]


# Displays the three most relevant documents.
for index in ranked_indices[:3]:
    print(f"Score: {semantic_scores[index]:.4f} | {documents[index]}")
