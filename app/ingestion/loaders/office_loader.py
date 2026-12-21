import sys
from pathlib import Path

import logfire
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".docx", ".pptx", ".xlsx"}


def parse_office(file_path: str) -> list[Document]:
    """
    Load an Office file (.docx, .pptx, .xlsx) into LangChain Documents using
    Docling, which preserves headings and tables as Markdown.
    Legacy binary formats (.doc, .ppt, .xls) are not supported.
    """
    suffix = Path(file_path).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported office format '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    with logfire.span("Office Parsing: (local)", filename=file_path):
        # Imported lazily: Docling is heavy.
        from langchain_docling import DoclingLoader
        from langchain_docling.loader import ExportType

        docs = DoclingLoader(file_path=file_path, export_type=ExportType.MARKDOWN).load()
        logfire.info("Office file parsed", documents=len(docs))
        return docs


if __name__ == "__main__":
    office_file = sys.argv[1] if len(sys.argv) > 1 else "report.docx"
    documents = parse_office(office_file)
    print(f"Loaded {len(documents)} document(s)")
    print(documents[0].page_content[:300] if documents else "No content")
    print("Completed")
