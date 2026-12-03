import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openrouter import ChatOpenRouter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    ParentDocumentRetriever,
)
from langchain_classic.retrievers.document_compressors import (
    LLMChainExtractor,
)
from langchain_classic.storage import InMemoryStore


load_dotenv()

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

model = ChatOpenRouter(
    model=os.getenv("OPENAI_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

query = "What is machine learning and what are its types?"


# --------------------------------------------------
# 2. SAMPLE DOCUMENTS
# --------------------------------------------------

documents = [
    Document(
        page_content=(
            "Machine learning is a branch of artificial intelligence "
            "that enables computers to learn patterns from data "
            "and make predictions without being explicitly programmed "
            "for every task."
        ),
        metadata={"source": "machine_learning.txt"},
    ),
    Document(
        page_content=(
            "The main types of machine learning are supervised learning, "
            "unsupervised learning, and reinforcement learning. "
            "Supervised learning uses labeled data. "
            "Unsupervised learning discovers patterns in unlabeled data. "
            "Reinforcement learning learns through rewards and penalties."
        ),
        metadata={"source": "ml_types.txt"},
    ),
    Document(
        page_content=(
            "Python is a popular programming language. "
            "It is widely used in web development, automation, "
            "data analysis, and artificial intelligence."
        ),
        metadata={"source": "python.txt"},
    ),
    Document(
        page_content=(
            "Machine learning is used in recommendation systems, "
            "fraud detection, image recognition, and predictive analytics."
        ),
        metadata={"source": "ml_applications.txt"},
    ),
    Document(
        page_content=(
            "Machine learning is a branch of artificial intelligence "
            "that enables systems to learn from data and improve "
            "their predictions."
        ),
        metadata={"source": "machine_learning_duplicate.txt"},
    ),
]


# --------------------------------------------------
# 3. BASIC CONTEXT SELECTION
# --------------------------------------------------


def basic_context_selection(
    docs,
    max_documents=3,
    max_words=150,
):
    selected = []
    seen = set()
    total_words = 0

    for doc in docs:
        # Remove empty documents
        content = doc.page_content.strip()

        if not content:
            continue

        # Remove duplicate content
        normalized = " ".join(content.lower().split())

        if normalized in seen:
            continue

        seen.add(normalized)

        # Keep only documents above relevance threshold
        score = doc.metadata.get("relevance_score", 0)

        if score < 0.65:
            continue

        # Manage context size using an approximate word budget
        word_count = len(content.split())

        if total_words + word_count > max_words:
            continue

        selected.append(doc)
        total_words += word_count

        if len(selected) >= max_documents:
            break

    return selected


# Simulated retrieval scores for this demonstration
scored_documents = [
    Document(
        page_content=documents[0].page_content,
        metadata={"source": "machine_learning.txt", "relevance_score": 0.95},
    ),
    Document(
        page_content=documents[1].page_content,
        metadata={"source": "ml_types.txt", "relevance_score": 0.92},
    ),
    Document(
        page_content=documents[2].page_content,
        metadata={"source": "python.txt", "relevance_score": 0.25},
    ),
    Document(
        page_content=documents[3].page_content,
        metadata={"source": "ml_applications.txt", "relevance_score": 0.88},
    ),
    Document(
        page_content=documents[4].page_content,
        metadata={"source": "machine_learning_duplicate.txt", "relevance_score": 0.90},
    ),
]

selected_docs = basic_context_selection(scored_documents)


print("\n========== BASIC CONTEXT SELECTION ==========")

for doc in selected_docs:
    print(f"\nSource :  {doc.metadata['source']}")
    print(doc.page_content)


# --------------------------------------------------
# 4. CONTEXTUAL COMPRESSION RETRIEVER
# --------------------------------------------------

print("\n========== CONTEXTUAL COMPRESSION ==========")

compression_vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="context_compression_demo",
)

base_retriever = compression_vectorstore.as_retriever(search_kwargs={"k": 5})

# LLM extracts only query-relevant information
compressor = LLMChainExtractor.from_llm(model)

compression_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor,
)

compressed_docs = compression_retriever.invoke(query)

for i, doc in enumerate(compressed_docs, start=1):
    print(f"\nCompressed Document {i}:")
    print(doc.page_content)


# --------------------------------------------------
# 5. PARENT DOCUMENT RETRIEVER
# --------------------------------------------------

print("\n========== PARENT DOCUMENT RETRIEVER ==========")

# Small chunks for accurate vector search
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=30,
)

parent_vectorstore = Chroma(
    collection_name="parent_document_demo",
    embedding_function=embeddings,
)

# Stores larger parent documents
docstore = InMemoryStore()

parent_retriever = ParentDocumentRetriever(
    vectorstore=parent_vectorstore,
    docstore=docstore,
    child_splitter=child_splitter,
)

# Split documents into children and store their parents
parent_retriever.add_documents(documents)

# Search using child chunks, return parent documents
parent_docs = parent_retriever.invoke(query)

for i, doc in enumerate(parent_docs, start=1):
    print(f"\nParent Document {i}:")
    print(doc.page_content)

print("\nContext Selection demonstration completed!")


# Context Selection is the process of choosing the most useful information from retrieved documents before sending it to an LLM.

# Remember our previous topics:
# - Semantic Retrieval finds relevant documents.
# - Hybrid Retrieval combines semantic and keyword search.
# - Re-ranking improves document ordering.
# But there is still a problem:

# Even after retrieval and re-ranking, some documents may contain irrelevant, duplicate, or unnecessary information.

# We don't want to send all that information to our LLM.
