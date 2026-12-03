import os
from dotenv import load_dotenv
from httpx2 import query
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# 1. Load environment variables
load_dotenv()


# 2. Configure embeddings
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


# 3. Create documents with metadata
documents = [
    Document(
        page_content="Python is widely used in artificial intelligence.",
        metadata={"category": "AI", "author": "Salman", "year": 2025},
    ),
    Document(
        page_content="Machine learning enables computers to learn from data.",
        metadata={"category": "AI", "author": "Ali", "year": 2024},
    ),
    Document(
        page_content="Deep learning uses neural networks.",
        metadata={"category": "AI", "author": "Salman", "year": 2024},
    ),
    Document(
        page_content="JavaScript is used for frontend web development.",
        metadata={"category": "Web", "author": "Salman", "year": 2025},
    ),
    Document(
        page_content="Python provides libraries like PyTorch and TensorFlow.",
        metadata={"category": "AI", "author": "Ahmed", "year": 2025},
    ),
    Document(
        page_content="HTML and CSS are fundamental web technologies.",
        metadata={"category": "Web", "author": "Ali", "year": 2024},
    ),
]


# 4. Create ChromaDB vector store
vector_store = Chroma.from_documents(
    documents=documents, embedding=embeddings, collection_name="metadata_filter_demo"
)


# 5. Define metadata filters
metadata_filter = {"$and": [{"category": "AI"}, {"author": "Salman"}]}


# 6. Create filtered retriever
retriever = vector_store.as_retriever(
    search_type="similarity", search_kwargs={"k": 3, "filter": metadata_filter}
)


# 7. Search query
query = "What technologies are used in artificial intelligence?"


# 8. Retrieve filtered documents
results = retriever.invoke(query)


print()
print("Results:", results)
print(f"\nTotal Results: {len(results)}")
print()


# 9. Display results
print("\n========== METADATA FILTERING ==========")
print(f"\nQuery: {query}")
print(f"Metadata Filter: {metadata_filter}")

for index, doc in enumerate(results, start=1):
    print(f"\nDocument {index}")
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")


print()
print("\n========== METADATA FILTERING WITH DIRECT VECTOR STORE SEARCH ==========")

query = "What technologies are used in artificial intelligence?"

results = vector_store.similarity_search(query=query, k=3, filter={"category": "AI"})

for index, doc in enumerate(results, start=1):
    print(f"\nDocument {index}")
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
