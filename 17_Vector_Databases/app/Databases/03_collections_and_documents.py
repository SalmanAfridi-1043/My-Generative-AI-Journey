import chromadb

# 1. Connect to persistent database
client = chromadb.PersistentClient(path="./chroma_db")

# 2. Create collections
ai_collection = client.get_or_create_collection(name="ai_documents")

python_collection = client.get_or_create_collection(name="python_documents")

# 3. Add documents to AI collection
ai_collection.upsert(
    ids=["ai1", "ai2"],
    documents=[
        "Artificial intelligence enables machines to perform intelligent tasks.",
        "Machine learning helps computers learn from data.",
    ],
    embeddings=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
    metadatas=[
        {"category": "AI", "year": 2025},
        {"category": "Machine Learning", "year": 2026},
    ],
)


# 4. Add documents to Python collection
python_collection.upsert(
    ids=["py1", "py2"],
    documents=[
        "Python is a beginner-friendly programming language.",
        "Python supports object-oriented programming.",
    ],
    embeddings=[[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]],
    metadatas=[{"category": "Programming"}, {"category": "OOP"}],
)

# 5. Display collection information
print("\n--- COLLECTIONS ---")

for collection in client.list_collections():
    print(f"Name: {collection.name} | Records: {collection.count()}")


# 6. Retrieve AI documents
print("\n--- AI DOCUMENTS ---")

results = ai_collection.get()

for doc_id, document, metadata in zip(
    results["ids"], results["documents"], results["metadatas"]
):
    print(f"\nID: {doc_id}")
    print(f"Document: {document}")
    print(f"Metadata: {metadata}")


# print("-------------------------------------------------------")

# # how to get a stored collection
# print("\n--- MY DOCUMENTS ---")

# # Get existing collection
# collection = client.get_collection("my_documents")

# # Retrieve stored records
# results = collection.get()

# for doc_id, document, metadata in zip(
#     results["ids"], results["documents"], results["metadatas"]
# ):
#     print(f"\nID: {doc_id}")
#     print(f"Document: {document}")
#     print(f"Metadata: {metadata}")
