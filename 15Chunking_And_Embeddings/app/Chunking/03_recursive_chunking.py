from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Sample document
document_text = """
Artificial Intelligence

Artificial Intelligence enables machines to perform tasks
that normally require human intelligence.

Machine Learning

Machine Learning is a subset of Artificial Intelligence.
It allows systems to learn patterns from data.

Deep Learning

Deep Learning uses neural networks to solve complex problems.
It is widely used in computer vision and natural language processing.
"""

# 2. Create recursive splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150, chunk_overlap=20, separators=["\n\n", "\n", " ", ""]
)

# 3. Split document
chunks = text_splitter.split_text(document_text)

# 4. Display chunks
print(f"Total Chunks: {len(chunks)}")

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print(chunk)
    print(f"Characters: {len(chunk)}")


# Recursive Chunking:
# Recursive Chunking divides a document into smaller chunks by trying different separators in a specific order.
# Unlike basic fixed-size splitting, it tries to preserve meaningful text boundaries.
# For example, it tries based on:
# 1. Paragraphs (\n\n)
# 2. Lines (\n)
# 3. Sentences or spaces ( )
# 4. Individual characters ("")

# chunk_overlap	-
# Repeated text between neighboring chunks
# it helps to maintain the meaning of text/paragraphs/sentences while spliting, so that the important part did miss out
