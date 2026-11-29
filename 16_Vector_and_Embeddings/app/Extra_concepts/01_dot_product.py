import numpy as np

# Two sample vectors
vector1 = np.array([2, 3, 4])
vector2 = np.array([1, 2, 3])

# Calculate dot product
similarity = np.dot(vector1, vector2)

print("Vector 1:", vector1)
print("Vector 2:", vector2)

print("\nDot Product:", similarity)


# Dot Product measures the similarity between two vectors by multiplying their corresponding values and adding the results.


# - Cosine Similarity: Measures the angle between vectors, ignoring their magnitude.

# - Dot Product: Considers both direction and magnitude.

# Why use Dot Product?
# - Faster when vectors are already normalized.
# - Commonly supported by vector search systems.
# - Useful when vector magnitude carries meaningful information.


# Important: If vectors are normalized, Dot Product and Cosine Similarity produce the same result.


# Remember !
# For our text-embedding search, Cosine Similarity is a good default choice. We learn Dot Product to understand other retrieval approaches.
