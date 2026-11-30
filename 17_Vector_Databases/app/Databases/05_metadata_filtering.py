from langchain_openai import OpenAIEmbeddings
import chromadb
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# Connect to existing persistent database
client = chromadb.PersistentClient(path="./chroma_db")

# Access existing collection
collection = client.get_collection(name="real_embedding_documents")

print("Total Documents:", collection.count())


# ----------------------------------
# PART 1: Metadata Filtering Only
# ----------------------------------

print("\n--- AI Documents (Metadata Filter) ---")

# now we ll extract the data from collection based on filters
results = collection.get(where={"category": "AI"}, include=["documents", "metadatas"])

for document, metadata in zip(results["documents"], results["metadatas"]):
    print(f"\nDocument: {document}")
    print(f"Metadata: {metadata}")


# ----------------------------------
# PART 2: Normal Vector Search
# ----------------------------------

query = "What is artificial intelligence?"

query_vector = embeddings.embed_query(query)

print("\n--- Normal Vector Search ---")

normal_results = collection.query(
    query_embeddings=[query_vector],
    n_results=3,
    include=["documents", "metadatas", "distances"],
)

for document, metadata, distance in zip(
    normal_results["documents"][0],
    normal_results["metadatas"][0],
    normal_results["distances"][0],
):
    print(f"\nDocument: {document}")
    print(f"Metadata: {metadata}")
    print(f"Distance: {distance}")


# ----------------------------------
# PART 3: Metadata + Vector Search
# ----------------------------------

print("\n--- AI Documents (Filtered Vector Search) ---")

filtered_results = collection.query(
    query_embeddings=[query_vector],
    n_results=3,
    where={"category": "AI"},
    include=["documents", "metadatas", "distances"],
)

for document, metadata, distance in zip(
    filtered_results["documents"][0],
    filtered_results["metadatas"][0],
    filtered_results["distances"][0],
):
    print(f"\nDocument: {document}")
    print(f"Metadata: {metadata}")
    print(f"Distance: {distance}")
