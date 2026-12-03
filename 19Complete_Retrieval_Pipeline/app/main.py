from app.services.retrieval_service import retrieve_documents


def main():
    """
    Run the LangChain Retrieval application.
    """

    print("\n====================================")
    print("     LANGCHAIN RETRIEVAL SYSTEM")
    print("====================================")

    query = input("\nEnter your question: ").strip()

    if not query:
        print("Please enter a valid question.")
        return

    print("\nSearching for relevant documents...\n")

    results = retrieve_documents(
        query=query,
        retrieval_k=5,
        rerank_top_n=3,
        max_context_chars=4000,
    )

    if not results:
        print("No relevant documents found.")
        return

    print("========== RETRIEVAL RESULTS ==========\n")

    for i, doc in enumerate(results, start=1):
        print(f"Result {i}")
        print("-" * 40)

        print(f"Content:\n{doc.page_content}")
        print(f"\nMetadata: {doc.metadata}")
        print()


if __name__ == "__main__":
    main()
