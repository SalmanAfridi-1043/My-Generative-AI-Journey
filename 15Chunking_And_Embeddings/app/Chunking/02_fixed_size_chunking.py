from langchain_text_splitters import CharacterTextSplitter

# 1. Sample document
document_text = """
Artificial Intelligence is transforming modern technology.
Machine Learning allows computers to learn from data.
Deep Learning uses neural networks to solve complex problems.
Natural Language Processing helps machines understand human language.
"""

# 2. Create a fixed-size splitter
text_splitter = CharacterTextSplitter(
    separator=" ", chunk_size=50, chunk_overlap=10, length_function=len
)

# 3. Split the document
chunks = text_splitter.split_text(document_text)

# 4. Display results
print(f"Total Chunks: {len(chunks)}")

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print(chunk)
    print(f"Characters: {len(chunk)}")


# Fixed-size Chunking
# Fixed-size Chunking divides a document into smaller chunks using a predefined size.
# above example shows the charactor based fixed chunking side. it divides the text into charactor based, no matter if the word or sentence get non meaningfull
