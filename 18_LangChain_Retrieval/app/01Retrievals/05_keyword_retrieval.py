from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever


# 1. Prepare documents
documents = [
    Document(
        page_content="Python is a popular programming language.",
        metadata={"category": "Programming"},
    ),
    Document(
        page_content="JavaScript is used for frontend web development.",
        metadata={"category": "Programming"},
    ),
    Document(
        page_content="Machine learning uses algorithms to learn from data.",
        metadata={"category": "AI"},
    ),
    Document(
        page_content="Deep learning uses artificial neural networks.",
        metadata={"category": "AI"},
    ),
    Document(
        page_content="Football is played between two teams.",
        metadata={"category": "Sports"},
    ),
]


# 2. Create BM25 retriever
# BM25Retriever - Implements BM25 keyword retrieval
# from_documents() - Builds the retriever
retriever = BM25Retriever.from_documents(documents, k=3)


# 3. Search query
query = "Python programming language"


# 4. Retrieve matching documents
results = retriever.invoke(query)


# 5. Display results
print("\nUSER QUERY:", query)

print("\nKEYWORD RETRIEVAL RESULTS:")

for index, doc in enumerate(results, start=1):
    print(f"\nResult {index}:")
    print("Content:", doc.page_content)
    print("Category:", doc.metadata["category"])
