import os
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from flashrank import Ranker, RerankRequest

load_dotenv()

# 1. Configure OpenRouter LLM
model = ChatOpenRouter(
    model=os.getenv("OPENAI_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 2. Configure embeddings
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# 3. Prepare sample documents
documents = [
    Document(
        page_content="Python is a popular programming language "
        "used in AI and machine learning."
    ),
    Document(
        page_content="Machine learning enables computers to learn patterns from data."
    ),
    Document(
        page_content="Deep learning uses neural networks to solve "
        "complex artificial intelligence problems."
    ),
    Document(
        page_content="JavaScript is commonly used for web development "
        "and interactive websites."
    ),
    Document(
        page_content="Supervised learning uses labeled data to train "
        "machine learning models."
    ),
    Document(
        page_content="Neural networks are inspired by the structure of the human brain."
    ),
]

# 4. Create vector store
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
)

# 5. Retrieve initial candidates
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

query = "How does machine learning work?"

initial_results = retriever.invoke(query)

print("\nINITIAL RETRIEVAL RESULTS:")

for index, doc in enumerate(initial_results, start=1):
    print(f"{index}. {doc.page_content}")


# --------------------------------------------------------
# 6. Initialize local FlashRank model
# This loads the local cross-encoder model | used by Ranker
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

# 7. Prepare documents for re-ranking | using initial results documents
passages = [
    {
        "id": index,
        "text": doc.page_content,
    }
    for index, doc in enumerate(initial_results)
]

# 8. Re-rank documents
rerank_request = RerankRequest(
    query=query,
    passages=passages,
)

reranked_results = ranker.rerank(rerank_request)


# print()
# print("\nRESULTS:", reranked_results)
# print()


# 9. Display re-ranked results
print("\nRE-RANKED RESULTS:")

for index, result in enumerate(reranked_results, start=1):
    print(f"\nRank: {index}")
    print(f"Score: {result['score']:.4f}")
    print(f"Document: {result['text']}")


# Re-ranking - means reordering retrieved documents based on how relevant they are to the user's original query.

# A normal retriever might return the top 5 documents based on vector similarity. But some results may be less relevant than others.

# A re-ranker evaluates the query and each retrieved document more carefully, then ranks them again.

# The key idea: Retrieval finds candidate documents; re-ranking improves their order.


# Flow of Re-ranking:
# User Query
#     ↓
# Vector Retriever (Top 10)
#     ↓
# Cross-Encoder Re-ranker
#     ↓
# Final Top 3 Documents
#     ↓
# LLM
