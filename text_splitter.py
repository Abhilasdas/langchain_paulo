from langchain_text_splitters import (
    TextSplitter,
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
)
from langchain_core.documents import Document
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

#Sample docuemnt for testing
SAMPLE_TEXT = """This is a sample document. It contains multiple sentences and paragraphs.
The purpose of this document is to test the text splitting functionality. We want to ensure that the text splitters can handle various scenarios, including different lengths of text, special characters, and formatting.
Here is a list of items:
1. Item one
2. Item two
3. Item three
We also want to test how the splitters handle headers and markdown formatting. For example, this    is a header:
# Header 1
And this is a sub-header: 
## Sub-header 1.1
Finally, we want to test the splitters with a longer paragraph that contains multiple sentences. This paragraph is intentionally long to test the splitting functionality. It should be split into smaller chunks based on the specified parameters. The splitters should be able to handle this without any issues.
"""     

SAMPLE_CODE = """def sample_function():
    print("This is a sample function.")
    for i in range(5):
        print(f"Iteration {i}")
    return "Function complete.
    
    def sample_inner_function():
        print("This is a sample inner function.")
    """

def recursive_character_splitter_test():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n", " ", ""]
        )
    documents = splitter.split_text(SAMPLE_TEXT)
    print(f"Original text length: {len(SAMPLE_TEXT)}")
    print(f"Number of chunks created: {len(documents)}")
    print(f"Chunk sizes: {[len(doc) for doc in documents]}")
    for i, doc in enumerate(documents):
        print(f"Document {i+1}: {doc}")


#chunk comparison test
def chunk_size_comparison_test():
    size = [50, 100, 200]
    print("====== Chunk size comparison test ======")
    for s in size:
        print(f"Chunk size: {s}")
        splitter = RecursiveCharacterTextSplitter(chunk_size=s, chunk_overlap=s // 5) # 20% overlap
        chunks = splitter.split_text(SAMPLE_TEXT)
        print(f"Number of chunks: {len(chunks)}")
        for i, chunk in enumerate(chunks):
            print(f"Chunk {i+1}: {chunk}\n")

#check overlap importance - Important for asking interview questions about it. 
def overlap_importance_test():
    print("====== Overlap importance test ======")
    chunk_size = 100
    overlaps = [0, 10, 20, 30]
    for overlap in overlaps:
        print(f"Chunk size: {chunk_size}, Overlap: {overlap}")
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
        chunks = splitter.split_text(SAMPLE_TEXT)
        print(f"Number of chunks: {len(chunks)}")
        for i, chunk in enumerate(chunks):
            print(f"Chunk {i+1}: {chunk}\n")

# LLM love markdo0wn header splitter test
def markdown_header_splitter_test():
    print("====== Markdown Header Splitter Test ======")
    headers_to_consider = [("# ", "h1"), ("## ", "h2"), ("### ", "h3")]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_consider)
    chunks = splitter.split_text(SAMPLE_TEXT)
    print(f"Number of chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1}: {chunk}\n")

# code splitting test
def code_splitter_test():
    print("====== Code Splitter Test ======")
    splitter = RecursiveCharacterTextSplitter.from_language(
        language="python", chunk_size=100, chunk_overlap=30
        )
    chunks = splitter.split_text(SAMPLE_CODE)
    print(f"Number of chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1}: {chunk}\n")

# document splitting test
def document_splitter_test():
    print("====== Document Splitter Test ======")
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_core.documents import Document

    loader = PyPDFLoader("/home/abhilas/Documents/oreilly/langchain_paulo/Data Engineering Components.pdf")  # Replace with your PDF file path
    documents = loader.load()
    print(f"Number of documents loaded: {len(documents)}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=20)
    split_documents = splitter.split_documents(documents)
    print(f"Number of split documents: {len(split_documents)}")
    for i, doc in enumerate(split_documents):
        print(f"Document {i+1}: {doc.page_content}\n")

if __name__ == "__main__":
    # recursive_character_splitter_test()
    # chunk_size_comparison_test()
    # overlap_importance_test()
    # markdown_header_splitter_test()
    # code_splitter_test()
    document_splitter_test()