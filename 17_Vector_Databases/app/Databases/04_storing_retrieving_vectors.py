from langchain_openai import OpenAIEmbeddings
import chromadb
from dotenv import load_dotenv
import os

load_dotenv()

# 1. Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# 2. Connect to persistent ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# 3. Create or access collection
collection = client.get_or_create_collection(name="real_embedding_documents")

# 4. Sample documents
documents = [
    "Python is a programming language.",
    "Machine learning helps computers learn from data.",
    "Deep learning uses neural networks.",
    "Football is a popular international sport.",
    "Artificial intelligence is transforming technology.",
]

ids = ["doc1", "doc2", "doc3", "doc4", "doc5"]

metadatas = [
    {"category": "Programming"},
    {"category": "AI"},
    {"category": "AI"},
    {"category": "Sports"},
    {"category": "AI"},
]

# 5. Generate real embeddings
vectors = embeddings.embed_documents(documents)

# 6. STORE documents and vectors
collection.upsert(ids=ids, documents=documents, embeddings=vectors, metadatas=metadatas)

print("\n--- STORAGE COMPLETED ---")
print("Total Records:", collection.count())


# ==================================
# 7. RETRIEVE USING VECTOR SEARCH
# ==================================

query = "How do computers learn from data?"
# query = "What uses neural networks?"

# Generate query embedding
query_vector = embeddings.embed_query(query)

# Search database
# collection.query() - Searches for similar vectors in DB
# n_results=3 - Retrieves three results
results = collection.query(query_embeddings=[query_vector], n_results=1)


print()
print(results)
print()

print("\n--- SEARCH RESULTS ---")

for i in range(len(results["ids"][0])):
    print(f"\nID: {results['ids'][0][i]}")
    print(f"Document: {results['documents'][0][i]}")
    print(f"Metadata: {results['metadatas'][0][i]}")
    print(f"Distance: {results['distances'][0][i]:.4f}")


# Important: Because we use upsert(), running the script again updates the same five IDs instead of creating duplicates.
