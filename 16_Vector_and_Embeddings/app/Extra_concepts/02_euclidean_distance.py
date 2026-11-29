import numpy as np

# Two sample vectors
vector1 = np.array([2, 3, 4])
vector2 = np.array([1, 2, 3])

# Calculate Euclidean distance
distance = np.linalg.norm(vector1 - vector2)

print("Vector 1:", vector1)
print("Vector 2:", vector2)

print("\nEuclidean Distance:", distance)


# Euclidean Distance measures the straight-line distance between two vectors.

# Why learn it?
# - Another common method for comparing vectors.
# - Used in clustering and similarity search.
# - Helps understand distance-based retrieval.

# Important: Smaller distance means vectors are closer.
