import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# 1. Load environment variables
load_dotenv()


# 2. Configure OpenRouter embeddings
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


# 3. Create sample documents
documents = [
    Document(
        page_content="Python is widely used for artificial intelligence and machine learning."
    ),
    Document(
        page_content="Python provides powerful AI libraries such as PyTorch and TensorFlow."
    ),
    Document(
        page_content="Machine learning allows computers to learn patterns from data."
    ),
    Document(
        page_content="Deep learning uses neural networks to solve complex problems."
    ),
    Document(page_content="JavaScript is mainly used for frontend web development."),
    Document(page_content="Football is played between two teams of eleven players."),
]


# 4. Create ChromaDB vector store
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="similarity_threshold_demo",
)


# 5. Configure similarity threshold retriever
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 6, "score_threshold": 0.50},
)


# 6. User query
query = "What is Python used for in AI?"


# 7. Retrieve relevant documents
results = retriever.invoke(query)


# 8. Display results
print("\n========== SIMILARITY THRESHOLD ==========")
print(f"\nQuery: {query}")
print(f"Minimum relevance score: 0.50")

if results:
    for index, doc in enumerate(results, start=1):
        print(f"\nDocument {index}")
        print(doc.page_content)
else:
    print("\nNo sufficiently relevant documents found.")


# Similarty threshold retrieval - used to filter out documents that are not relevant enough based on a predefined threshold (score/value).
# Similarity Threshold - Returns documents meeting a minimum score


# search_type - Enables threshold-based retrieval
# k - Maximum candidate documents
# score_threshold - Minimum acceptable relevance score for k value.
