import sys

import logfire
from langchain_core.documents import Document
from langchain_community.document_loaders import BSHTMLLoader


def parse_html(file_path: str) -> list[Document]:
    """
    Load an HTML file into a LangChain Document with BeautifulSoup.
    Text is extracted with newline separators; the page <title> lands in metadata.
    """
    with logfire.span("HTML Parsing: (local)", filename=file_path):
        docs = BSHTMLLoader(
            file_path,
            open_encoding="utf-8",
            bs_kwargs={"features": "lxml"},
            get_text_separator="\n",
        ).load()
        docs = [d for d in docs if d.page_content.strip()]
        logfire.info("HTML parsed", documents=len(docs))
        return docs


if __name__ == "__main__":
    html_file = sys.argv[1] if len(sys.argv) > 1 else "page.html"
    documents = parse_html(html_file)
    print(f"Loaded {len(documents)} document(s)")
    print(documents[0].page_content[:300] if documents else "No content")
    print("Completed")
