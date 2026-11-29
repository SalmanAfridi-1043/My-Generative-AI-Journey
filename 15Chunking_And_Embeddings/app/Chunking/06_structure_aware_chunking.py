from langchain_text_splitters import MarkdownHeaderTextSplitter

# get document path
document_path = "file.md"

# open document in read only mode and read its data in a variable
with open(document_path, "r", encoding="utf-8") as file:
    document_text = file.read()


# 2. Define document headers | used by splitter to split on these rules
headers_to_split_on = [
    ("#", "Chapter"),
    ("##", "Section"),
    ("###", "Subsection"),
]

# 3. Create structure-aware splitter
text_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)


# 4. Split document
chunks = text_splitter.split_text(document_text)


# 5. Display results
print(f"Total Chunks: {len(chunks)}")

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print("Content:")
    print(chunk.page_content)

    print("Metadata:")
    print(chunk.metadata)


# Structure-aware Chunking:
# Structure-aware Chunking divides documents based on their existing structure rather than arbitrary character limits.
# It understands document elements such as:
# - Headings and subheadings
# - Paragraphs
# - Tables
# - Lists
# - Sections
# - Page boundaries
