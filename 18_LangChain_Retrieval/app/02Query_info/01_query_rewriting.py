from langchain_openrouter import ChatOpenRouter
import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from openai import api_key


# 1. Load environment variables
load_dotenv()


# 2. Configure OpenRouter LLM
model = ChatOpenRouter(
    model=os.getenv("OPENAI_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


# 3. Configure embeddings
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


# 4. Create sample documents
documents = [
    Document(
        page_content="Python is widely used in artificial intelligence because of its simple syntax and powerful libraries."
    ),
    Document(
        page_content="Machine learning allows computers to learn patterns from data and make predictions."
    ),
    Document(
        page_content="Deep learning uses neural networks with multiple layers to solve complex AI problems."
    ),
    Document(
        page_content="TensorFlow and PyTorch are popular Python frameworks for deep learning."
    ),
    Document(
        page_content="Natural language processing helps computers understand and process human language."
    ),
    Document(
        page_content="JavaScript is mainly used for frontend and web application development."
    ),
]


# 5. Create query rewriting prompt
rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
        You are a search query optimization assistant.

        Your task is to rewrite the user's query into a clear,
        specific search query.

        Rules:
        - Preserve the original meaning and intent.
        - Keep important technical terms and names.
        - Remove unnecessary conversational wording.
        - Do not answer the question.
        - Return only the rewritten query.
        """,
        ),
        ("human", "Original query: {query}"),
    ]
)


# 5. Build query rewriting chain
rewrite_chain = rewrite_prompt | model | StrOutputParser()


# 6. Create ChromaDB vector store
vector_store = Chroma.from_documents(
    documents=documents, embedding=embeddings, collection_name="query_rewriting_demo"
)


# 7. Create semantic retriever
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})


# 8. Original user query
original_query = "Tell me about Python AI stuff."


# 9. Rewrite the query using LLM
rewritten_query = rewrite_chain.invoke({"query": original_query}).strip()

if not rewritten_query:
    raise ValueError("The LLM returned an empty rewritten query.")


# 10. Retrieve using rewritten query
results = retriever.invoke(rewritten_query)


print("\n========== Inspecting results ==========")
print("results", results)
print()


# 11. Display results
print("\n========== QUERY REWRITING ==========")

print(f"\nOriginal Query:\n{original_query}")

print(f"\nRewritten Query:\n{rewritten_query}")

print("\n========== RETRIEVED DOCUMENTS ==========")

for index, doc in enumerate(results, start=1):
    print(f"\nDocument {index}")
    print(doc.page_content)

if not results:
    print("\nNo relevant documents found.")


# Query Rewriting means improving or reformulating the user's original query before sending it to a retriever.

# Why is it useful:
# A better search query can help the retriever find more relevant documents.
