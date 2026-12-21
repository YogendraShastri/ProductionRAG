import sys

import logfire
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader

_ENCODINGS = ("utf-8", "utf-16", "latin-1")  # latin-1 never fails, so it goes last


def parse_text(file_path: str) -> list[Document]:
    """
    Load a plain-text file (.txt, .md, .csv, ...) into a single LangChain Document.
    Tries a few common encodings so odd files don't crash ingestion.
    """
    with logfire.span("Text Parsing: (local)", filename=file_path):
        for encoding in _ENCODINGS:
            try:
                docs = TextLoader(file_path, encoding=encoding).load()
            except (RuntimeError, UnicodeError):  # TextLoader wraps decode errors in RuntimeError
                continue
            logfire.info("Text parsed", encoding=encoding, documents=len(docs))
            return docs
        raise ValueError(f"Could not decode {file_path} with {_ENCODINGS}")


if __name__ == "__main__":
    text_file = sys.argv[1] if len(sys.argv) > 1 else "notes.txt"
    documents = parse_text(text_file)
    print(f"Loaded {len(documents)} document(s)")
    print(documents[0].page_content[:300] if documents else "No content")
    print("Completed")
