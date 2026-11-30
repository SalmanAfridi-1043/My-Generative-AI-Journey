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

# 2. Create persistent ChromaDB client
client = chromadb.PersistentClient(path="./chromadb_practice")

# 3. Create collection
collection = client.get_or_create_collection(name="learning_documents")

# 4. Define documents
documents = [
    "Python is a popular programming language.",
    "Machine learning is a branch of artificial intelligence.",
    "Football is a popular international sport.",
]

ids = ["doc1", "doc2", "doc3"]

metadatas = [{"category": "Programming"}, {"category": "AI"}, {"category": "Sports"}]

# 5. Generate embeddings
vectors = embeddings.embed_documents(documents)

# 6. Store documents
collection.upsert(ids=ids, documents=documents, embeddings=vectors, metadatas=metadatas)

# print()
# print(collection)
# print("Documents stored:", collection.count())
# print()

# 7. Search documents
query = "What is artificial intelligence?"
# query = "What is sport?"

query_vector = embeddings.embed_query(query)

results = collection.query(query_embeddings=[query_vector], n_results=2)


# records = collection.get(include=["embeddings", "metadatas"])
# print(records)


# 8. Display results
print("\n--- Search Results ---")

for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
    print("\nDocument:", document)
    print("Metadata:", metadata)


# Client()	Creates temporary/on-memory database
# PersistentClient()	Creates persistent/on-storage database
# get_or_create_collection()	Creates or accesses collection
# upsert()	Adds or updates records
# count()	Counts records
# query()	Performs similarity search
# get()	Retrieves records
# delete()	Deletes records


# ChromaDB is an open-source vector database used to store, manage, and retrieve embeddings along with their associated documents and metadata.
# it act as a store for vectors is well as a real database features
