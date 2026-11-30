import chromadb

# 1. Create persistent ChromaDB client (permanently in storage)
client = chromadb.PersistentClient(path="./chroma_db")

# 2. Create or access collection
collection = client.get_or_create_collection(name="my_documents")

# 3. Add sample documents
# upsert() - Inserts or updates records | avoid duplicates
collection.upsert(
    ids=["1", "2", "3"],
    documents=[
        "Python is a programming language.",
        "Machine learning helps computers learn.",
        "Vector databases store embeddings.",
    ],
    embeddings=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
)

# 4. Display stored records
print("\n--- DATABASE INFORMATION ---")

# count() - Counts stored records
print("Total Records:", collection.count())

print("\nStored Documents:")

results = collection.get()

# print(results)

for doc_id, document in zip(results["ids"], results["documents"]):
    print(f"ID: {doc_id} | Document: {document}")

print("\nDatabase setup completed!")


# One additional core concept:
# - Client() → In-memory storage.
# - PersistentClient() → Local persistent storage.
# - upsert() → Insert or update.
# - add() → Insert new records; duplicate IDs cause an error.
