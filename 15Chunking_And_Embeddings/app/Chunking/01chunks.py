from langchain_core.documents import Document

# 1. Sample document
document_text = """
Artificial Intelligence

Artificial Intelligence enables machines to perform
tasks that normally require human intelligence.

Machine Learning

Machine Learning is a subset of AI.
It allows systems to learn patterns from data.

Deep Learning

Deep Learning uses neural networks
to solve complex problems.
"""

# 2. Divide document into paragraphs
paragraphs = document_text.strip().split("\n\n")

# 3. Create individual chunks
chunks = []

for index, paragraph in enumerate(paragraphs):
    chunk = Document(
        page_content=paragraph.strip(),
        metadata={"source": "ai_research.txt", "chunk_id": index},
    )

    chunks.append(chunk)

# 4. Display chunks
print(f"Total Chunks: {len(chunks)}")


for chunk in chunks:
    print("\n------------------------")
    print(f"Chunk ID: {chunk.metadata['chunk_id']}")
    print(f"Source: {chunk.metadata['source']}")
    print(f"Content:\n{chunk.page_content}")
