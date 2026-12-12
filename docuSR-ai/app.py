import streamlit as st

from src.ingestion import process_multiple_pdfs
from src.vectorstore import create_vectorstore
from src.rag_graph import ask_question
from src.summarizer import summarize_documents
from src.evaluation import save_feedback, get_feedback_statistics

st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")

st.title("📚 DocuMind AI")
st.caption("Intelligent Document Assistant powered by RAG, LangChain and LangGraph")

for key, default in {
    "vectorstore": None,
    "chunks": [],
    "messages": [],
    "processed_files": [],
    "document_summary": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Document Manager")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            try:
                with st.spinner("Extracting text and building the knowledge base..."):
                    chunks = process_multiple_pdfs(uploaded_files)
                    vectorstore = create_vectorstore(chunks)

                st.session_state.vectorstore = vectorstore
                st.session_state.chunks = chunks
                st.session_state.processed_files = [f.name for f in uploaded_files]
                st.session_state.messages = []
                st.session_state.document_summary = None
                st.success(f"Processed {len(uploaded_files)} PDF(s) into {len(chunks)} chunks.")
            except Exception as exc:
                st.error(f"Document processing failed: {exc}")

    top_k = st.slider("Number of retrieved passages", 1, 8, 4)

    if st.session_state.vectorstore:
        st.success("Knowledge base ready")
        st.write(f"Documents: {len(st.session_state.processed_files)}")
        st.write(f"Chunks: {len(st.session_state.chunks)}")
        for name in st.session_state.processed_files:
            st.caption(f"📄 {name}")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

chat_tab, summary_tab, evaluation_tab = st.tabs(
    ["💬 Chat", "📝 Summarize", "📊 Feedback analytics"]
)

with chat_tab:
    st.subheader("Ask your documents")

    if not st.session_state.vectorstore:
        st.info("Upload and process PDF documents using the sidebar to begin.")
    else:
        for index, message in enumerate(st.session_state.messages):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("sources"):
                    with st.expander("View retrieved sources"):
                        for source in message["sources"]:
                            st.markdown(
                                f"**{source['source']} — Page {source['page']}**"
                            )
                            st.caption(source["content"][:700])

                    feedback_key = f"feedback_{message['id']}"
                    if not message.get("feedback_submitted", False):
                        rating = st.radio(
                            "Was this answer helpful?",
                            ["Positive", "Negative"],
                            key=feedback_key,
                            horizontal=True,
                        )
                        if st.button("Submit feedback", key=f"submit_{message['id']}"):
                            save_feedback(
                                message["question"],
                                message["content"],
                                rating,
                                message["sources"],
                            )
                            st.session_state.messages[index]["feedback_submitted"] = True
                            st.success("Feedback saved.")
                            st.rerun()
                    else:
                        st.caption("Feedback submitted.")

        question = st.chat_input("Ask a question about your uploaded documents...")
        if question:
            st.session_state.messages.append(
                {"role": "user", "content": question}
            )

            history = "\n".join(
                f"{m['role']}: {m['content']}"
                for m in st.session_state.messages[-7:-1]
            )

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving information and generating an answer..."):
                    try:
                        result = ask_question(
                            vectorstore=st.session_state.vectorstore,
                            question=question,
                            chat_history=history,
                            top_k=top_k,
                        )
                        st.markdown(result["answer"])
                        with st.expander("View retrieved sources"):
                            for source in result["sources"]:
                                st.markdown(
                                    f"**{source['source']} — Page {source['page']}**"
                                )
                                st.caption(source["content"][:700])

                        import uuid
                        st.session_state.messages.append({
                            "id": str(uuid.uuid4()),
                            "role": "assistant",
                            "question": question,
                            "content": result["answer"],
                            "sources": result["sources"],
                            "feedback_submitted": False,
                        })
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not answer this question: {exc}")

with summary_tab:
    st.subheader("Document summarization")
    if not st.session_state.chunks:
        st.info("Process at least one PDF first.")
    else:
        if st.button("Generate summary"):
            try:
                with st.spinner("Summarizing document content..."):
                    st.session_state.document_summary = summarize_documents(
                        st.session_state.chunks
                    )
            except Exception as exc:
                st.error(f"Summary generation failed: {exc}")

        if st.session_state.document_summary:
            st.markdown(st.session_state.document_summary)
            st.download_button(
                "Download summary",
                data=st.session_state.document_summary,
                file_name="documind_summary.txt",
                mime="text/plain",
            )

with evaluation_tab:
    st.subheader("User feedback")
    stats = get_feedback_statistics()
    col1, col2, col3 = st.columns(3)
    col1.metric("Total feedback", stats["total"])
    col2.metric("Positive", stats["positive"])
    col3.metric("Negative", stats["negative"])
    if stats["total"]:
        rate = 100 * stats["positive"] / stats["total"]
        st.metric("Positive feedback rate", f"{rate:.1f}%")
    else:
        st.info("Feedback statistics will appear after users rate answers.")
