from langchain_core.documents import Document

from app.retrieval.hybrid_retriever import get_hybrid_results
from app.retrieval.reranker import rerank_documents
from app.retrieval.context_selector import select_context


def retrieve_documents(
    query: str,
    retrieval_k: int = 5,
    rerank_top_n: int = 3,
    max_context_chars: int = 4000,
) -> list[Document]:
    """
    Execute the complete retrieval pipeline.
    """

    # Step 1: Hybrid retrieval
    retrieved_documents = get_hybrid_results(
        query=query,
        k=retrieval_k,
    )

    # Step 2: Re-ranking
    ranked_documents = rerank_documents(
        query=query,
        documents=retrieved_documents,
        top_n=rerank_top_n,
    )

    # Step 3: Context selection
    selected_documents = select_context(
        documents=ranked_documents,
        max_chars=max_context_chars,
    )

    return selected_documents
