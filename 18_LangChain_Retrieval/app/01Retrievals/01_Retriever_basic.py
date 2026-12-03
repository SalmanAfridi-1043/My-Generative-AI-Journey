from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever


# 1. Create sample documents
documents = [
    Document(
        page_content="Python is a popular programming language.",
        metadata={"category": "Programming"},
    ),
    Document(
        page_content="Machine learning is a branch of artificial intelligence.",
        metadata={"category": "AI"},
    ),
    Document(
        page_content="Deep learning uses neural networks to learn patterns.",
        metadata={"category": "AI"},
    ),
    Document(
        page_content="Football is one of the most popular sports worldwide.",
        metadata={"category": "Sports"},
    ),
    Document(
        page_content="JavaScript is commonly used for web development.",
        metadata={"category": "Programming"},
    ),
]


# 2. Create a retriever
# BM25Retriever - Retriever class to create it
# from_documents() - Builds a retriever from documents
retriever = BM25Retriever.from_documents(documents, k=2)


# print()
# print("Retriever : ", retriever)
# print()


# 3. User query
query = "What is machine learning?"


# 4. Retrieve relevant documents
results = retriever.invoke(query)

print()
print("Results : ", results)
print()

# 5. Display results
print("\nUSER QUERY : ", query)

print("\nRETRIEVED DOCUMENTS : ")

for index, document in enumerate(results, start=1):
    print(f"\nResult {index}:")
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)


# A Retriever is a component that finds relevant documents or text chunks based on a user's query.

# We'll create our first retriever using LangChain's BM25Retriever.

# Because BM25 is a keyword-based retriever, not a semantic retriever.
# Your query contains the words "what", "is", "machine", "learning". BM25 ranks documents based on keyword matching, so it can sometimes return irrelevant results.
