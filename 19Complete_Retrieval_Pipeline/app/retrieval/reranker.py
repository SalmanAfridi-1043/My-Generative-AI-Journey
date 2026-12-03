import re
from langchain_core.documents import Document
from app.core.llm import model


def rerank_documents(
    query: str,
    documents: list[Document],
    top_n: int = 3,
) -> list[Document]:
    """
    Re-rank retrieved documents using an LLM.
    """

    if not documents:
        return []

    formatted_documents = "\n\n".join(
        f"Document {i}:\n{doc.page_content}" for i, doc in enumerate(documents, start=1)
    )

    prompt = f"""
        You are a document relevance evaluator.

        User Query: {query}

        Retrieved Documents:
        {formatted_documents}

            Your task:
            1. Evaluate each document based on its relevance to the query.
            2. Rank documents from most relevant to least relevant.
            3. Return ONLY the document numbers in ranking order.

            Example output:
            2, 1, 3

            Do not include explanations or additional text.
        """

    # Requests relevance ranking
    response = model().invoke(prompt)

    response_text = response.content

    # Extract document numbers from the LLM response.
    ranked_ids = [
        int(number)
        for number in re.findall(r"\d+", response_text)
        if 1 <= int(number) <= len(documents)
    ]

    # Remove duplicate IDs while preserving ranking order.
    ranked_ids = list(dict.fromkeys(ranked_ids))

    # Add any missing documents in their original order.
    for doc_id in range(1, len(documents) + 1):
        if doc_id not in ranked_ids:
            ranked_ids.append(doc_id)

    # Return documents in their new ranking order.
    return [documents[doc_id - 1] for doc_id in ranked_ids[:top_n]]
