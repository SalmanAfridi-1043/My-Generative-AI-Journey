from qdrant_client import QdrantClient, models

# 1. Create persistent local Qdrant database
client = QdrantClient(path="./qdrant_data")

# 2. Create collection
collection_name = "learning_documents"


if not client.collection_exists(collection_name):
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
        # size=3: Each vector contains three dimensions.
        # - COSINE: Uses cosine similarity to compare vectors.
    )

# 3. Insert points/records/vectors
client.upsert(
    collection_name=collection_name,
    points=[
        models.PointStruct(
            id=1,
            vector=[0.9, 0.2, 0.3],
            payload={"document": "Machine learning is part of AI", "category": "AI"},
            # - payload: Additional document information.
        ),
        models.PointStruct(
            id=2,
            vector=[0.1, 0.8, 0.4],
            payload={"document": "Football is a popular sport", "category": "Sports"},
        ),
        models.PointStruct(
            id=3,
            vector=[0.8, 0.3, 0.2],
            payload={
                "document": "Python is a programming language",
                "category": "Programming",
            },
        ),
    ],
)

# print("\nClient : ", client)
# print("Documents stored successfully!")


# 4. Retrieve collection from DB
info = client.get_collection(collection_name)

# print("\nInfo :", info)
# print("Total points:", info.points_count)


# 5. Perform vector similarity search
query_vector = [0.85, 0.25, 0.3]


# returns a list of closest points/records/vectors
# Finds the three most similar vectors in a given collection.
results = client.query_points(
    collection_name=collection_name, query=query_vector, limit=3
)

# print()
# print("Results : ", results)
# print()


print("\n--- QDRANT SEARCH RESULTS ---")

for point in results.points:
    print("\nID:", point.id)
    print("Score:", point.score)
    print("Document:", point.payload["document"])
    print("Category:", point.payload["category"])


# 6. Metadata filtering
print("\n--- AI DOCUMENTS ONLY ---")

# Retrieves records whose category is AI ("category":"AI")
filtered_results = client.scroll(
    collection_name=collection_name,
    scroll_filter=models.Filter(
        must=[
            models.FieldCondition(key="category", match=models.MatchValue(value="AI"))
        ]
    ),
    limit=10,
    with_payload=True,
)


# print()
# print("Filtered Results : ", filtered_results)
# print()


for point in filtered_results[0]:
    print(point.payload["document"])


# 7. Close database
client.close()


# Qdrant is an open-source vector database designed to store, manage, and search vector embeddings efficiently.
# It is particularly useful for AI applications that need advanced filtering and scalable vector retrieval.

# Collection/table - Stores related vector records
# Point - Individual record containing a vector
# Payload - Additional information or metadata

# in Qdrant, vector/record is represented by a point
