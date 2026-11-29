from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# Sample text
text = "Artificial Intelligence is transforming technology."

# Generate embedding
vector = embeddings.embed_query(text)

# Inspect dimensions
print("\n--- EMBEDDING DIMENSIONS ---")
print(f"Input Text: {text}")
print(f"\nTotal Dimensions: {len(vector)}")
print(f"\nFirst 10 Values: {vector[:10]}")
print(f"\nVector Data Type: {type(vector)}")
