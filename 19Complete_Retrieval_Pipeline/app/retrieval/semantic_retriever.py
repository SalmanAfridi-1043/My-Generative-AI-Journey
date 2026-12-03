from langchain_chroma import Chroma
from app.core.embeddings import embeddings
from app.data.sample_documents import load_sample_documents


def create_vector_store() -> Chroma:
    """
    Create a ChromaDB vector store and add sample documents.
    """

    vector_store = Chroma(
        collection_name="retrieval_documents",
        embedding_function=embeddings(),
        persist_directory="./chroma_db",
    )

    documents = load_sample_documents()

    # Stable IDs prevent duplicate records when this runs again.
    document_ids = [f"doc-{i}" for i in range(len(documents))]

    vector_store.add_documents(
        documents=documents,
        ids=document_ids,
    )

    return vector_store


def get_semantic_retriever(k: int = 3):
    """
    Return a semantic retriever from the vector store.
    """

    vector_store = create_vector_store()

    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    return retriever
