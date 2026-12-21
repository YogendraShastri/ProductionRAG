from langchain_text_splitters import RecursiveCharacterTextSplitter
import logfire
from typing import List


def chunk_text(text: str, chunk_size: int = 1500, chunk_overlap: int = 300) -> List[str]:
    """
    Split text into chunks using RecursiveCharacterTextSplitter.

    Tries to split on paragraphs first, then lines, sentences, words, and
    finally characters, so chunks stay semantically coherent and never
    exceed `chunk_size` characters.
    """
    with logfire.span("text chunking", text_length=len(text)):
        if not text.strip():
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        chunks = splitter.split_text(text)
        logfire.info("chunking complete", num_chunks=len(chunks))
        return chunks
