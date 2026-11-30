import faiss
import numpy as np

# 1. Create sample document embeddings
documents = [
    "Python is a programming language",
    "Machine learning is a branch of AI",
    "Football is a popular sport",
    "Deep learning uses neural networks",
    "Java is another programming language",
]

# Dummy vectors for learning FAISS
vectors = np.array(
    [
        [0.9, 0.1, 0.2],
        [0.8, 0.2, 0.3],
        [0.1, 0.9, 0.8],
        [0.85, 0.15, 0.25],
        [0.88, 0.12, 0.3],
    ],
    dtype="float32",
)


# 2. Create FAISS index | dimension: Number of values in each vector.
dimension = 3

# IndexFlatL2: Performs exact nearest-neighbor search using Euclidean distance.
# Here, index is a store and each vector contains 3 values.
# In short: index represents the FAISS search structure that stores and searches your vectors.
index = faiss.IndexFlatL2(dimension)


# 3. Store vectors to store
index.add(vectors)


print("Total vectors:", index.ntotal)


# 4. Create a user query vector
query_vector = np.array([[0.87, 0.13, 0.25]], dtype="float32")


# 5. Search for similar vectors
k = 3

# distances: Distance of each result.
# indices: Position of each matching vector.
distances, indices = index.search(query_vector, k)


# 6. Display results
print("\n--- FAISS Search Results ---")

for distance, idx in zip(distances[0], indices[0]):
    print("\nDocument:", documents[idx])
    print("Distance:", distance)
    print("Index:", idx)


# FAISS stands for Facebook AI Similarity Search.
# It is a library that helps us search for similar vectors efficiently.
# A user asks a question, and we convert that question into a vector.
# FAISS helps us quickly find the most similar vectors.
