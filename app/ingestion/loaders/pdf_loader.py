import sys

import logfire
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader


def parse_pdf(file_path: str) -> list[Document]:
    """
    Load a PDF into LangChain Documents (one per page) using PyPDFLoader.
    If any page yields no text (scanned / image-heavy), re-parse the whole
    file with Docling (OCR + layout aware) and return that instead.
    """
    with logfire.span("PDF Parsing: (local)", filename=file_path):
        docs = PyPDFLoader(file_path).load()
        empty_pages = [d.metadata.get("page") for d in docs if not d.page_content.strip()]

        if docs and not empty_pages:
            logfire.info("PDF parsed with pypdf", pages=len(docs))
            return docs

        logfire.warn(
            "pypdf returned empty pages, falling back to Docling",
            empty_pages=empty_pages,
            total_pages=len(docs),
        )
        return _parse_pdf_docling(file_path)


def _parse_pdf_docling(file_path: str) -> list[Document]:
    # Imported lazily: Docling is heavy and only needed for the fallback.
    from langchain_docling import DoclingLoader
    from langchain_docling.loader import ExportType

    docs = DoclingLoader(file_path=file_path, export_type=ExportType.MARKDOWN).load()
    logfire.info("PDF parsed with Docling", documents=len(docs))
    return docs


if __name__ == "__main__":
    pdf_file = sys.argv[1] if len(sys.argv) > 1 else "Mahindra_Thar_Car_Manual.pdf"
    documents = parse_pdf(pdf_file)
    print(f"Loaded {len(documents)} document(s)")
    print(documents[0].page_content[:300] if documents else "No content")
    print("Completed")
