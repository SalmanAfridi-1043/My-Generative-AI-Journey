import numpy as np
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

# --------------------------------
# 1. Manual Vector Comparison
# --------------------------------

vector1 = np.array([1, 2, 3])
vector2 = np.array([2, 4, 6])
vector3 = np.array([3, 1, 2])


def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)

    magnitude1 = np.linalg.norm(v1)
    magnitude2 = np.linalg.norm(v2)

    return dot_product / (magnitude1 * magnitude2)


print("\n--- MANUAL VECTOR COMPARISON ---")

print("Vector 1 vs Vector 2:", cosine_similarity(vector1, vector2))

print("Vector 1 vs Vector 3:", cosine_similarity(vector1, vector3))


# --------------------------------
# 2. Real Text Embedding Comparison
# --------------------------------

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

sentences = [
    "Python is used for programming.",
    "Python is a popular programming language.",
    "Football is a popular sport.",
]

# sentences = [
#     "I love artificial intelligence.",
#     "AI technology is very interesting.",
#     "I enjoy playing football.",
# ]


vectors = embeddings.embed_documents(sentences)


print("\n--- TEXT SIMILARITY COMPARISON ---")

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = cosine_similarity(np.array(vectors[i]), np.array(vectors[j]))

        print(f"\nSentence 1: {sentences[i]}")
        print(f"Sentence 2: {sentences[j]}")
        print(f"Similarity: {score:.4f}")


# Cosine Similarity measures how similar two vectors are by calculating the angle between them.
