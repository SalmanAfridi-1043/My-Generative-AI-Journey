from langchain_community.retrievers import BM25Retriever
from app.data.sample_documents import load_sample_documents


def get_keyword_retriever(k: int = 3) -> BM25Retriever:
    """
    Create and return a BM25 keyword retriever.
    """

    documents = load_sample_documents()

    retriever = BM25Retriever.from_documents(
        documents=documents,
        k=k,
    )

    return retriever
