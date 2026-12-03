import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

# 1. Load environment variables
load_dotenv()

# 2. Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# 3. User query
query = "What is machine learning?"

# 4. Convert query into vector
query_vector = embeddings.embed_query(query)

# 5. Display results
print("Original Query:")
print(query)

print("\nQuery Embedding:")
print(query_vector)

print("\nVector Dimensions:")
print(len(query_vector))


# Query Embedding means converting a user's question into a numerical vector using an embedding model.
