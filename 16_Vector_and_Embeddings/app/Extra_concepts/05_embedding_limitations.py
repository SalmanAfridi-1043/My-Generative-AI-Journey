from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import os


load_dotenv()


embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


# Example sentences
sentences = [
    "Apple is a technology company.",
    "Apple is a fruit.",
    "The bank provides financial services.",
    "The river bank is covered with trees.",
    "Python is a programming language.",
]

# Generate embeddings
vectors = embeddings.embed_documents(sentences)

# Compare selected sentence pairs
pairs = [(0, 1), (2, 3), (0, 4)]

print("\n--- EMBEDDING LIMITATIONS DEMO ---")

for i, j in pairs:
    score = cosine_similarity([vectors[i]], [vectors[j]])[0][0]

    print(f"\nSentence 1: {sentences[i]}")
    print(f"Sentence 2: {sentences[j]}")
    print(f"Similarity: {score:.4f}")


# What to Observe
# - Apple (company) vs Apple (fruit): same word, different meanings.
# - Bank (financial institution) vs river bank: same word, different contexts.
# - Python programming vs Apple technology: different concepts.

# The model may produce similarity scores that don't perfectly reflect the distinctions we expect.

# Important: Similarity is not the same as understanding or factual verification.
