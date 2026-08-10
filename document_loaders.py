import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
    DirectoryLoader,
    PyPDFLoader,
)
from langchain_core.documents import Document
from dotenv import load_dotenv
load_dotenv()


def load_text_file():
    """Load a text file using TextLoader."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(b"This is a sample text file for testing.\n This file is used to demonstrate the TextLoader in LangChain.")
        temp_file_path = temp_file.name

    try:
        loader = TextLoader(temp_file_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} document(s) from the text file.")
        print(f"Content of the first document:\n{documents[0].page_content}")
        print(f"Metadata of the first document:\n{documents[0].metadata}")
        
        for doc in documents:
            print(doc)
            print("Loaded Document:", doc.page_content)
    finally:
        os.remove(temp_file_path)

def web_loader():
    """Load a PDF file from a URL using PyPDFLoader."""
    loader = WebBaseLoader("https://docling-project.github.io/docling/")
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s) from the web page.")
    if documents:
        print(f"Content of the first document:\n{documents[0].page_content}")
        print(f"Metadata of the first document:\n{documents[0].metadata}")

def lazy_loader():
    """Load documents from a directory lazily using DirectoryLoader."""
    # Create a temporary directory with sample text files
    with tempfile.TemporaryDirectory() as temp_dir:
        file_paths = []
        for i in range(3):
            file_path = Path(temp_dir) / f"sample_{i}.txt"
            with open(file_path, "w") as f:
                f.write(f"This is sample text file {i} for testing.\n")
            file_paths.append(file_path)

        loader = DirectoryLoader(temp_dir, glob="*.txt", loader_cls=TextLoader)
        documents = loader.load()
        print(f"Loaded {len(documents)} document(s) from the directory.")
        documents = loader.lazy_load()
        for doc in documents:
            print(f"Content of document:\n{doc.page_content}")
            print(f"Metadata of document:\n{doc.metadata}")

def doc_structure():
    doc = Document(page_content="This is a sample document.",
                    metadata={"source": "test_source.txt",
                    "length": 42,
                    "tags": ["sample", "test"],
                    "created_at": "2024-06-01T12:00:00Z",
                    "author": "John Doe"})
    print(f"Document structure:\n{doc}")
    print(f"page_content type: {type(doc.page_content)}")
    print(f"Content of the document:\n{doc.page_content}")
    print(f"Metadata of the document:\n{doc.metadata}")

    # Documents are immutable, so you cannot change the content or metadata after creation.
    updated_doc = Document(page_content= doc.page_content + " This is an updated document.",
                        metadata={"source": "updated_source.txt",
                        "length": 50,
                        "tags": ["updated", "test"],
                        "created_at": "2024-06-02T12:00:00Z",
                        "author": "Jane Doe"})
    print(f"Updated Document structure:\n{updated_doc}")

def pdf_loader():
    """Load a PDF file using PyPDFLoader."""
    # Create a temporary PDF file for testing
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
        temp_pdf.write(b"%PDF-1.4\n% This is a sample PDF file for testing.\n")
        temp_pdf_path = temp_pdf.name
    try:
        loader = PyPDFLoader("/home/abhilas/Documents/oreilly/langchain_paulo/Data Engineering Components.pdf")
        documents = loader.load()
        print(f"Loaded {len(documents)} document(s) from the PDF file.")
        # if documents:
        #     print(f"Content of the first document:\n{documents[0].page_content}")
        #     print(f"Metadata of the first document:\n{documents[0].metadata}")
        for i, doc in enumerate(documents):
            if i == 3:
                break
            print(f"Content of document {i}:\n{doc.page_content}")
            print(f"Metadata of document {i}:\n{doc.metadata}")
    finally:
        os.remove(temp_pdf_path)

if __name__ == "__main__":
    # load_text_file()
    # web_loader()
    # lazy_loader()
    # doc_structure()
    pdf_loader()
