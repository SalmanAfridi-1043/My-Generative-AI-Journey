import os
from dotenv import load_dotenv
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


# 3. Create sample documents
documents = [
    Document(page_content="Python is widely used in artificial intelligence."),
    Document(page_content="Machine learning allows computers to learn from data."),
    Document(page_content="Deep learning uses neural networks."),
    Document(page_content="Python provides libraries like PyTorch and TensorFlow."),
    Document(page_content="JavaScript is commonly used for web development."),
    Document(
        page_content="Natural language processing helps computers understand text."
    ),
    Document(page_content="Computer vision enables machines to understand images."),
]


# 4. Create ChromaDB vector store
vector_store = Chroma.from_documents(
    documents=documents, embedding=embeddings, collection_name="top_k_demo"
)


# 5. Configure Top-K retrieval for retriever
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})


# 6. User query
query = "What technologies are used in AI development?"


# 7. Retrieve documents
results = retriever.invoke(query)


# 8. Display results
print("\n========== TOP-K RETRIEVAL ==========")
print(f"Query: {query}")
print(f"Requested K: 3")
print(f"Retrieved Documents: {len(results)}")

for index, doc in enumerate(results, start=1):
    print(f"\nDocument {index}")
    print(doc.page_content)
