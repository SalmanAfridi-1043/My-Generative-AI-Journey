from langchain_openai import OpenAIEmbeddings
from sklearn.feature_extraction.text import CountVectorizer
from dotenv import load_dotenv
import os


load_dotenv()


# Sample text
texts = [
    "Artificial Intelligence enables intelligent machines",
    "Machine Learning allows computers to learn",
]

# --------------------------------
# 1. DENSE VECTOR
# --------------------------------

print("\n========== DENSE VECTOR ==========")

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# embed_query - used to pass single string/text only
dense_vector = embeddings.embed_query(texts[0])

print("Dense Vector:")
print(dense_vector[:10])  # values upto 10
print("Total Dimensions:", len(dense_vector))


# --------------------------------
# 2. SPARSE VECTOR
# --------------------------------

print("\n========== SPARSE VECTOR ==========")


# CountVectorizer - Converts text into word-count vectors
vectorizer = CountVectorizer()


# fit_transform() - Learns vocabulary and generates sparse vectors
sparse_matrix = vectorizer.fit_transform(texts)

# Display vocabulary
print("Vocabulary:")
print(vectorizer.get_feature_names_out())

# Display sparse representation
print("\nSparse Vector:")
print(sparse_matrix[0])

# Convert sparse vector to dense array for comparison
sparse_dense_array = sparse_matrix[0].toarray()[0]

print("\nSparse Vector as Array:")
print(sparse_dense_array)

print("Total Dimensions:", sparse_matrix.shape[1])

# --------------------------------
# 3. COMPARISON
# --------------------------------

print("\n========== COMPARISON ==========")

print("Dense Non-zero Values:", sum(value != 0 for value in dense_vector))

print("Sparse Non-zero Values:", sparse_matrix[0].nnz)
