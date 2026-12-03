from collections import defaultdict
from langchain_core.documents import Document

from app.retrieval.semantic_retriever import get_semantic_retriever
from app.retrieval.keyword_retriever import get_keyword_retriever


def get_hybrid_results(
    query: str,
    k: int = 3,
    semantic_weight: float = 0.5,
    keyword_weight: float = 0.5,
) -> list[Document]:
    """
    Combine semantic and keyword retrieval using RRF.
    """

    semantic_retriever = get_semantic_retriever(k=k)
    keyword_retriever = get_keyword_retriever(k=k)

    semantic_results = semantic_retriever.invoke(query)
    keyword_results = keyword_retriever.invoke(query)

    scores = defaultdict(float)
    documents = {}

    # Combine semantic retrieval rankings.
    for rank, doc in enumerate(semantic_results, start=1):
        doc_id = doc.page_content
        scores[doc_id] += semantic_weight / (60 + rank)
        documents[doc_id] = doc

    # Combine keyword retrieval rankings.
    for rank, doc in enumerate(keyword_results, start=1):
        doc_id = doc.page_content
        scores[doc_id] += keyword_weight / (60 + rank)
        documents[doc_id] = doc

    # Sort documents by their combined RRF scores.
    ranked_results = sorted(
        scores,
        key=lambda doc_id: scores[doc_id],
        reverse=True,
    )

    return [documents[doc_id] for doc_id in ranked_results[:k]]
