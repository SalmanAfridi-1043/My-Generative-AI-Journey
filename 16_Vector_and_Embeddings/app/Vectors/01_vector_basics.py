# 1. Create vectors
vector_1 = [0.25, 0.48, -0.12, 0.89]
vector_2 = [0.30, 0.52, -0.10, 0.85]

# 2. Display vectors
print("Vector 1:", vector_1)
print("Vector 2:", vector_2)

# 3. Check vector dimensions
print("\nVector 1 Dimensions:", len(vector_1))
print("Vector 2 Dimensions:", len(vector_2))

# 4. Access individual values
print("\nFirst Value:", vector_1[0])
print("Second Value:", vector_1[1])

# 5. Compare corresponding values
print("\nDifference Between Vectors:")

for index in range(len(vector_1)):
    difference = vector_1[index] - vector_2[index]
    print(f"Dimension {index + 1}: {difference}")


# What is a Vector:
# A Vector is simply an ordered collection of numerical values.
