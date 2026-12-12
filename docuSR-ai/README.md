# DocuMind AI — Intelligent Document Assistant

A local, multi-PDF question-answering application built with Retrieval-Augmented
Generation (RAG), LangChain, LangGraph, Hugging Face embeddings, FAISS, Ollama,
PyMuPDF, and Streamlit.

## Features

- Upload and process multiple text-based PDF files.
- Extract page text and preserve filename/page metadata.
- Split documents into overlapping chunks.
- Create sentence-transformer embeddings locally.
- Store and retrieve vectors using FAISS.
- Run a LangGraph retrieval-and-generation workflow.
- Answer questions with source filename and page references.
- Maintain conversational context during a Streamlit session.
- Generate document summaries using a map-reduce approach.
- Collect user feedback and display basic statistics.
- Run the LLM locally using Ollama; no paid model API is required.

## Requirements

- Python 3.11 recommended
- Ollama installed and running
- Enough RAM and disk space for the embedding model and local LLM

## Setup (Windows PowerShell)

```powershell
git clone https://github.com/YOUR-USERNAME/documind-ai.git
cd documind-ai

py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

Copy-Item .env.example .env
ollama pull qwen2.5:1.5b

streamlit run app.py
```

If PowerShell blocks activation, use Command Prompt:

```cmd
venv\\Scripts\\activate.bat
```

Then run the install and Streamlit commands.

## Run Ollama

Make sure Ollama is running locally. Check installed models:

```bash
ollama list
```

The default model is `qwen2.5:1.5b`. Change `LLM_MODEL` in `.env` if you use another Ollama model.

## How it works

1. PyMuPDF extracts text from PDFs.
2. LangChain text splitters divide text into chunks.
3. Hugging Face creates embeddings.
4. FAISS indexes the embedded chunks.
5. A LangGraph workflow retrieves relevant chunks.
6. LangChain sends the context and question to the local Ollama model.
7. Streamlit displays the answer and source references.

## Limitations

- OCR for scanned/image-only PDFs is not included.
- The FAISS index currently exists in application memory and is rebuilt after a restart.
- Feedback statistics are user ratings, not an objective RAG benchmark.
- Source references show retrieved passages; verify important answers against the original PDF.
- This is a portfolio/demo application, not a security-reviewed production document system.

## Future improvements

- Hybrid search (BM25 + vector search)
- Cross-encoder reranking
- Conditional LangGraph routing and retrieval retries
- RAGAS-based evaluation with a curated test dataset
- OCR support for scanned PDFs
- Persistent FAISS storage and document deletion
- Authentication, access controls, and deployment hardening
- Docker and automated tests

## Repository hygiene

Do not commit `.env`, private PDFs, virtual environments, or evaluation logs containing sensitive information.
