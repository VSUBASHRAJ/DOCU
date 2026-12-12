from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from config import LLM_MODEL, OLLAMA_BASE_URL, RETRIEVAL_TOP_K
from src.prompts import RAG_SYSTEM_PROMPT, RAG_HUMAN_PROMPT


class RAGState(TypedDict, total=False):
    question: str
    chat_history: str
    context: str
    sources: list
    answer: str


def get_llm():
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
        num_predict=512,
    )


def build_rag_graph(vectorstore, top_k=None):
    llm = get_llm()
    k = top_k or RETRIEVAL_TOP_K

    def retrieve_node(state: RAGState):
        docs = vectorstore.similarity_search(state["question"], k=k)
        context_parts = []
        sources = []

        for doc in docs:
            # PyMuPDFLoader page metadata is zero-based.
            page_number = int(doc.metadata.get("page", 0)) + 1
            source_name = doc.metadata.get("source", "Unknown document")
            context_parts.append(
                f"Source: {source_name}\\nPage: {page_number}\\n"
                f"Content: {doc.page_content}"
            )
            sources.append({
                "source": source_name,
                "page": page_number,
                "content": doc.page_content,
            })

        return {
            "context": "\\n\\n---\\n\\n".join(context_parts),
            "sources": sources,
        }

    def generate_node(state: RAGState):
        if not state.get("context", "").strip():
            return {"answer": "The uploaded documents do not contain this information."}

        prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", RAG_HUMAN_PROMPT),
        ])
        response = (prompt | llm).invoke({
            "context": state["context"],
            "chat_history": state.get("chat_history", ""),
            "question": state["question"],
        })
        return {"answer": response.content}

    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()


def ask_question(vectorstore, question, chat_history="", top_k=None):
    graph = build_rag_graph(vectorstore, top_k=top_k)
    result = graph.invoke({
        "question": question,
        "chat_history": chat_history,
    })
    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
    }
