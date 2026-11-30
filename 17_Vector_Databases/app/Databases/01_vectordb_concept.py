import chromadb

# 1. Create an in-memory ChromaDB client (stores data on RAM for now)
client = chromadb.Client()

# 2. Create a collection/table/relation/stroage blueprint for vectors
collection = client.create_collection(name="learning_vectors")

# 3. Add sample documents
collection.add(
    ids=["1", "2", "3", "4"],
    documents=[
        "Python is a programming language.",
        "Machine learning helps computers learn.",
        "Football is a popular sport.",
        "RAG is a technique used in modern LLM.",
    ],
    embeddings=[
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
        [1.0, 1.1, 1.2],
    ],
)

# 4. Check stored records
results = collection.get()


# Collection.get() does not return embeddings by default in your ChromaDB version. So you will explicitly request them given below.
# results = collection.get(include=["documents", "embeddings", "metadatas"])


# print()
# print(results)
# print()


print("\n--- STORED VECTOR DATABASE DATA ---")

print("IDs:", results["ids"])
print("Documents:", results["documents"])
print("Embeddings:", results["embeddings"])

# 5. Display total records
print("\nTotal Records:", collection.count())
