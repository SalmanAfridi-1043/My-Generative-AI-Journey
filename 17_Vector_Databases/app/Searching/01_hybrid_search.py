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

# Connect to existing ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="real_embedding_documents")

# User query
query = "Python programming and machine learning"

# --------------------------------
# PART 1: Keyword Search
# --------------------------------

print("\n--- KEYWORD SEARCH ---")

# get all records from collection
all_records = collection.get(include=["documents", "metadatas"])

keyword_results = []

for doc_id, document, metadata in zip(
    all_records["ids"], all_records["documents"], all_records["metadatas"]
):
    if any(word in document.lower() for word in query.lower().split()):
        keyword_results.append(doc_id)

print("Keyword Results:", keyword_results)


# --------------------------------
# PART 2: Semantic Search
# --------------------------------

print("\n--- SEMANTIC SEARCH ---")

query_vector = embeddings.embed_query(query)

semantic_results = collection.query(query_embeddings=[query_vector], n_results=3)

semantic_ids = semantic_results["ids"][0]

print("Semantic Results:", semantic_ids)


# --------------------------------
# PART 3: Reciprocal Rank Fusion
# --------------------------------

print("\n--- HYBRID SEARCH (RRF) ---")


def reciprocal_rank_fusion(result_lists, k=60):
    scores = {}

    for results in result_lists:
        for rank, doc_id in enumerate(results, start=1):
            if doc_id not in scores:
                scores[doc_id] = 0

            scores[doc_id] += 1 / (k + rank)

    ranked_results = sorted(scores.items(), key=lambda item: item[1], reverse=True)

    return ranked_results


hybrid_results = reciprocal_rank_fusion([keyword_results, semantic_ids])

# Display final results
for doc_id, score in hybrid_results:
    print(f"\nDocument ID: {doc_id}")
    print(f"RRF Score: {score:.5f}")

    record = collection.get(ids=[doc_id], include=["documents", "metadatas"])

    print("Document:", record["documents"][0])
    print("Metadata:", record["metadatas"][0])
