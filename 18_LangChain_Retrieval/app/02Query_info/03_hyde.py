import os
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. Configure OpenRouter LLM
model = ChatOpenRouter(
    model=os.getenv("OPENAI_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 2. Configure embeddings
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# 3. Prepare sample documents
documents = [
    Document(
        page_content="Machine learning allows computers to learn patterns "
        "from data without explicit programming."
    ),
    Document(
        page_content="Supervised learning trains models using labeled "
        "datasets and known outputs."
    ),
    Document(
        page_content="Unsupervised learning discovers hidden patterns "
        "in unlabeled datasets."
    ),
    Document(
        page_content="Deep learning uses multi-layered neural networks "
        "to learn complex representations."
    ),
    Document(
        page_content="Reinforcement learning trains agents through "
        "rewards and penalties."
    ),
]

# 4. Create vector store
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
)

# 5. Define hypothetical document prompt
hyde_prompt = ChatPromptTemplate.from_template(
    """
    Write a short, informative passage that could answer this question.

    Question: {question}

    Write only the hypothetical passage.
    """
)

# 6. Create HyDE generation chain
hyde_chain = hyde_prompt | model | StrOutputParser()

# 7. Original user query
query = "How do computers learn?"

# 8. Generate hypothetical document
hypothetical_document = hyde_chain.invoke({"question": query})

print("\nORIGINAL QUERY:")
print(query)

print("\nHYPOTHETICAL DOCUMENT:")
print(hypothetical_document)

# 9. Convert hypothetical document into embedding
hyde_embedding = embeddings.embed_query(hypothetical_document)

# 10. Search using hypothetical document embedding
results = vector_store.similarity_search_by_vector(
    embedding=hyde_embedding,
    k=3,
)


# 11. Display actual retrieved documents
print("\nACTUAL RETRIEVED DOCUMENTS:")

for index, doc in enumerate(results, start=1):
    print(f"\nDocument {index}:")
    print(doc.page_content)


# HyDE stands for Hypothetical Document Embeddings.
# It is a retrieval technique that helps when a user's short query doesn't closely match the wording or detail level of documents in your vector database.

# Instead of embedding the user's query directly:
# 1. The LLM generates a hypothetical answer or document related to the query.
# 2. We convert that hypothetical text into an embedding.
# 3. We search the vector database using that embedding.
# 4. We retrieve the actual documents that are semantically similar.

# Important: The hypothetical document is only a search aid. It is not treated as factual evidence or returned as the final answer.
