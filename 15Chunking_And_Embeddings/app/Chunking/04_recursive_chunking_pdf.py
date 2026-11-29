from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("file.pdf")
document = loader.load()

# 2. Create recursive splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=250, chunk_overlap=35, separators=["\n\n", "\n", " ", ""]
)

# 3. Split documents method instead of split text
chunks = text_splitter.split_documents(document)


# print(chunks)
# print(len(chunks))
# print(chunks[0].metadata)


# 4. Display chunks
for index, chunk in enumerate(chunks):
    print()
    print(f"\n--- Chunk {index + 1} ---")
    print(chunk.page_content)
