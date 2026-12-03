import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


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
        page_content="Python is a popular programming language used in AI and machine learning.",
        metadata={"source": "python.txt"},
    ),
    Document(
        page_content="Machine learning enables computers to learn patterns from data.",
        metadata={"source": "ml.txt"},
    ),
    Document(
        page_content="Deep learning uses neural networks with multiple layers.",
        metadata={"source": "deep_learning.txt"},
    ),
    Document(
        page_content="Python provides libraries such as TensorFlow and PyTorch for AI development.",
        metadata={"source": "libraries.txt"},
    ),
    Document(
        page_content="JavaScript is commonly used for frontend and web development.",
        metadata={"source": "javascript.txt"},
    ),
    Document(
        page_content="Natural language processing helps computers understand human language.",
        metadata={"source": "nlp.txt"},
    ),
]


# 4. Create ChromaDB vector store
vector_store = Chroma.from_documents(
    documents=documents, embedding=embeddings, collection_name="hybrid_retrieval_demo"
)


# 5. Create semantic retriever
semantic_retriever = vector_store.as_retriever(
    search_type="similarity", search_kwargs={"k": 3}
)

# 6. Create keyword retriever
keyword_retriever = BM25Retriever.from_documents(documents)

keyword_retriever.k = 3


# 7. Combine both retrievers using EnsembleRetriever
# retrievers - list of Retrieval systems to combine
# weights - Importance of each retriever (0-1 , we can adjust it)
# 0.5 - 50% weight for each retriever
hybrid_retriever = EnsembleRetriever(
    retrievers=[semantic_retriever, keyword_retriever], weights=[0.5, 0.5]
)


# print()
# print("Hybrid retrieval : ", hybrid_retriever)
# print()


# 8. Search using hybrid retrieval
query = "How is Python useful for artificial intelligence?"

results = hybrid_retriever.invoke(query)


# print()
# print("Hybrid retrieval Results: ", results)
# print()


# 9. Display final results
print("\n========== HYBRID RETRIEVAL ==========")
print(f"\nQuery: {query}")

for index, doc in enumerate(results, start=1):
    print(f"\nResult {index}")
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
