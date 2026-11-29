import numpy as np

# Original vector
vector = np.array([3, 4])

# Calculate magnitude
magnitude = np.linalg.norm(vector)

# Normalize vector
normalized_vector = vector / magnitude

print("Original Vector:", vector)
print("Original Magnitude:", magnitude)

print("\nNormalized Vector:", normalized_vector)
print("Normalized Magnitude:", np.linalg.norm(normalized_vector))


# Vector Normalization means converting a vector into a unit vector with a magnitude (length) of 1.

# Why is it important?
# - Makes vector magnitudes consistent.
# - Helps with similarity calculations.
# - Makes dot product equivalent to cosine similarity when both vectors are normalized.
