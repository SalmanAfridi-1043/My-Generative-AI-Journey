import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma


load_dotenv()

# 1. Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# 2. Create sample documents
documents = [
    Document(
        page_content="Machine learning allows computers to learn from data.",
        metadata={"category": "AI"},
    ),
    Document(
        page_content="Deep learning uses neural networks to solve complex problems.",
        metadata={"category": "AI"},
    ),
    Document(
        page_content="Python is widely used for software development.",
        metadata={"category": "Programming"},
    ),
    Document(
        page_content="Football is played by two teams of eleven players.",
        metadata={"category": "Sports"},
    ),
    Document(
        page_content="Artificial intelligence enables machines to perform intelligent tasks.",
        metadata={"category": "AI"},
    ),
]

# 3. Store documents in ChromaDB
# Chroma.from_documents() - Creates embeddings and stores documents
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="semantic_retrieval_demo",
    persist_directory="./chroma_db",
)

# 4. Create a LangChain retriever
# as_retriever() - Converts vector store into a retriever
# search_type="similarity" - Uses similarity-based retrieval
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})


# print()
# print("Retriever : ", retriever)
# print()


# 5. Search using a natural-language query
query = "How do computers learn from information?"


results = retriever.invoke(query)


# print()
# print("Results : ", results)
# print()


# 6. Display retrieved documents
print("\n\nUSER QUERY:", query)
print("\nSEMANTIC RETRIEVAL RESULTS:")

for index, doc in enumerate(results, start=1):
    print(f"\nResult {index}:")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)
