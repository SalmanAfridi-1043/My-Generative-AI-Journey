from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

# 1. Load environment variables
load_dotenv()

# 2. Initialize embedding model through OpenRouter
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# 3. Sample document
document_text = """
Artificial Intelligence enables machines to perform
tasks that normally require human intelligence.

AI is widely used in healthcare, education, and robotics.
It helps automate complex tasks and improve productivity.

Machine Learning is a subset of Artificial Intelligence.
It allows computers to learn patterns from data.

Deep Learning uses neural networks with multiple layers.
It is commonly used in image recognition and NLP.
"""

# 4. Create semantic chunker
text_splitter = SemanticChunker(
    embeddings, breakpoint_threshold_type="percentile", breakpoint_threshold_amount=90
)


# 5. Generate semantic chunks
chunks = text_splitter.create_documents([document_text])


# below line is used to remove the chunk with empty content only
chunks = [chunk for chunk in chunks if chunk.page_content.strip()]


# print(chunks)

# 6. Display results
print(f"Total Chunks: {len(chunks)}")

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print(chunk.page_content)
    print(f"Characters: {len(chunk.page_content)}")


# Semantic Chunking:
# Semantic Chunking divides a document based on the meaning and context of the text, rather than simply using character counts or separators.
# It tries to keep related information together and create a new chunk when the topic or meaning changes.


# embeddings - Converts text into numerical representations
# breakpoint_threshold_type - Determines how semantic differences are detected. it can be percentile, standard_deviation etc.
# percentile - Uses a percentile threshold to identify topic boundaries
# breakpoint_threshold_amount - Controls the sensitivity of splitting
# create_documents() - Generates LangChain Document objects
