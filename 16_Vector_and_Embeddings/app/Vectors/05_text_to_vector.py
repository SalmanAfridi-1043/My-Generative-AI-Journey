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

# --------------------------------
# 1. Convert Single Text to Vector
# --------------------------------

text = "Artificial Intelligence is transforming the world."


# embed_query()	Converts one text into a vector
vector = embeddings.embed_query(text)

print("\n--- SINGLE TEXT EMBEDDING ---")
print("Text:", text)
print("Dimensions:", len(vector))
print("First 5 values:", vector[:5])


# --------------------------------
# 2. Convert Multiple Texts to Vectors
# --------------------------------

texts = [
    "Python is a programming language.",
    "Machine learning is a branch of AI.",
    "Vector databases store numerical vectors.",
]


# embed_documents()	Converts multiple texts into vectors
vectors = embeddings.embed_documents(texts)

print("\n--- MULTIPLE TEXT EMBEDDINGS ---")

print("Total Texts:", len(texts))
print("Total Vectors:", len(vectors))

for index, vector in enumerate(vectors):
    print(f"\nText {index + 1}: {texts[index]}")
    print("Dimensions:", len(vector))
    print("First 5 values:", vector[:5])
