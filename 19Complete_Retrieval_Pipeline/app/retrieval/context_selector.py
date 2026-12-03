from langchain_core.documents import Document


def select_context(
    documents: list[Document],
    max_chars: int = 4000,
) -> list[Document]:
    """
    Select relevant documents within a maximum character limit.
    """

    selected_documents = []
    seen_documents = set()
    total_chars = 0

    for doc in documents:
        # Skip duplicate documents.
        content = doc.page_content.strip()

        if not content or content in seen_documents:
            continue

        # Check whether the document fits within the limit | context window check
        if total_chars + len(content) > max_chars:
            continue

        selected_documents.append(doc)
        seen_documents.add(content)
        total_chars += len(content)

    return selected_documents


# This file contains a function to select relevant documents within a maximum character limit for use as context in the LLM.

# its main task is to filter out duplicate documents and ensure that the total character count of the selected documents does not exceed the specified limit. This is important for maintaining efficiency and relevance when providing context to a language model.
