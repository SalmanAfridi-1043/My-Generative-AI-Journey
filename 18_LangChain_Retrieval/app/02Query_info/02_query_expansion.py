from langchain_openrouter import ChatOpenRouter
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_classic.retrievers import MultiQueryRetriever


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
        "from data without being explicitly programmed."
    ),
    Document(
        page_content="Deep learning uses neural networks with multiple "
        "layers to learn complex patterns."
    ),
    Document(
        page_content="Artificial intelligence systems can improve their "
        "performance through training and experience."
    ),
    Document(
        page_content="Supervised learning trains models using labeled "
        "datasets and known correct outputs."
    ),
    Document(
        page_content="Unsupervised learning discovers hidden patterns "
        "and structures in unlabeled data."
    ),
]

# 4. Create vector store
vector_store = Chroma.from_documents(
    documents=documents, embedding=embeddings, collection_name="query_expansion_demo"
)

# 5. Create a normal semantic retriever | search_type is similarity search by default
base_retriever = vector_store.as_retriever(search_kwargs={"k": 2})


# 6. Create Multi-Query Retriever | works in parallel mode
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=model,
    include_original=True,
    # Whether to include the original query in the list of generated queries.
)

# Enable logging of generated queries
multi_query_retriever.verbose = True

# 7. Perform query expansion and retrieval
original_query = "How does AI learn?"

results = multi_query_retriever.invoke(original_query)


# 8. Display results
print("\nORIGINAL QUERY:")
print(original_query)

print("\nRETRIEVED DOCUMENTS:")

for index, doc in enumerate(results, start=1):
    print(f"\nDocument {index}:")
    print(doc.page_content)


# Query Expansion means generating multiple alternative search queries from one original query to improve retrieval coverage.

# For example, the original query:
# How does AI learn?

# Can be expanded into:
# 1. How do artificial intelligence systems learn?
# 2. What are the machine learning training methods?
# 3. How do AI models learn patterns from data?

# MultiQueryRetriever - retriever used to automate the multi queries process in parallel
