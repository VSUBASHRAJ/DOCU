import tempfile
import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP


def process_pdf(file_path: str, file_name: str):
    """Load a PDF, preserve page metadata, and split it into chunks."""
    documents = PyMuPDFLoader(file_path).load()

    for document in documents:
        document.metadata["source"] = file_name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\\n\\n", "\\n", ". ", " ", ""],
    )
    chunks = [
        chunk for chunk in splitter.split_documents(documents)
        if chunk.page_content.strip()
    ]

    if not chunks:
        raise ValueError(
            f"No extractable text found in '{file_name}'. "
            "The PDF may be scanned; OCR support is not included yet."
        )
    return chunks


def process_multiple_pdfs(uploaded_files):
    """Process Streamlit uploaded files without trusting their filenames as paths."""
    all_chunks = []
    for uploaded_file in uploaded_files:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            all_chunks.extend(process_pdf(temp_path, uploaded_file.name))
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    if not all_chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")
    return all_chunks
