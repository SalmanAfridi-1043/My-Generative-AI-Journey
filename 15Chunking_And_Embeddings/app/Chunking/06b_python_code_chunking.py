from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

# 1. Get Python document path
document_path = "06_structure_aware_chunking.py"

# 2. Read Python source code
with open(document_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# 3. Create Python-aware splitter | .from_language() - to mention the language so that splitter will spit it acc to its syntax
text_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON, chunk_size=300, chunk_overlap=30
)

# 4. Split Python code
chunks = text_splitter.create_documents([document_text])


# 5. Display chunks
print(f"Total Chunks: {len(chunks)}")

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print("Content:")
    print(chunk.page_content)

    print("Metadata:")
    print(chunk.metadata)
