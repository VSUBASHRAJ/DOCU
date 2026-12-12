from langchain_community.vectorstores import FAISS
from src.embeddings import get_embedding_model


def create_vectorstore(chunks):
    if not chunks:
        raise ValueError("Cannot create a vector database from empty documents.")
    return FAISS.from_documents(
        documents=chunks,
        embedding=get_embedding_model(),
    )


def retrieve_documents(vectorstore, question, k=4):
    return vectorstore.similarity_search(question, k=k)
