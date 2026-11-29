from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Sample document
document_text = """
Artificial Intelligence is transforming modern technology.
Machine Learning allows computers to learn patterns from data.
Deep Learning uses neural networks to solve complex problems.
Natural Language Processing helps machines understand human language.
Computer Vision enables machines to understand images and videos.
"""

# 2. Configure chunk size and overlap
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=40,
    chunk_overlap=10,
)


# 3. Split document
chunks = text_splitter.create_documents([document_text])


# print(chunks)

# 4. Display results
print(f"Total Chunks: {len(chunks)}")

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print(chunk.page_content)
    print(f"Characters: {len(chunk.page_content)}")
