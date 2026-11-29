from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os


# 1. Load environment variables
load_dotenv()


# 2. Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# 3. Sample sentences
texts = [
    "I love programming.",
    "I enjoy writing code.",
    "The weather is very cold today.",
]

# 4. Generate embeddings
vectors = embeddings.embed_documents(texts)

# 5. Inspect results
for index, vector in enumerate(vectors):
    print(f"\n--- Text {index + 1} ---")
    print("Original Text:", texts[index])

    print("Vector Dimensions:", len(vector))

    print("First 10 Vector Values:")
    print(vector[:10])

    print("Total Values:", len(vector))


# An Embedding Model is an AI model that converts text, images, or other data into numerical vectors called embeddings.
