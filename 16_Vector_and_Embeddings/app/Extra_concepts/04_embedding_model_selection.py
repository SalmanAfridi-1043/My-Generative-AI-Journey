from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

# Selected embedding model
model_name = "openai/text-embedding-3-small"
# model_name = "openai/text-embedding-3-large"

embeddings = OpenAIEmbeddings(
    model=model_name,
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# Test embedding
text = "Artificial intelligence is transforming technology."

vector = embeddings.embed_query(text)

print("Model:", model_name)
print("Text:", text)
print("Embedding Dimensions:", len(vector))


# Embedding Model Selection means choosing the right model to convert text into vectors.

# Why is it important?
# - Different models produce different embeddings.
# - Models have different dimensions, performance, and costs.
# - The right model improves retrieval quality and efficiency.


# Consider these four factors:
# 1. Quality: How accurately does it represent text meaning?
# 2. Dimensions: How much storage does it require?
# 3. Cost: How much does generating embeddings cost?
# 4. Speed: How quickly does it generate embeddings?
