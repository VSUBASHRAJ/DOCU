from langchain_core.prompts import ChatPromptTemplate
from src.rag_graph import get_llm
from src.prompts import SUMMARY_PROMPT, FINAL_SUMMARY_PROMPT


def summarize_documents(documents, group_size=5):
    """Summarize chunks in batches, then combine the intermediate summaries."""
    if not documents:
        return "No document content is available."

    llm = get_llm()
    partial_summaries = []
    map_prompt = ChatPromptTemplate.from_template(SUMMARY_PROMPT)
    reduce_prompt = ChatPromptTemplate.from_template(FINAL_SUMMARY_PROMPT)

    for start in range(0, len(documents), group_size):
        group = documents[start:start + group_size]
        context = "\n\n".join(doc.page_content for doc in group)
        result = (map_prompt | llm).invoke({"context": context})
        partial_summaries.append(result.content)

    # Reduce in batches as well, to avoid sending an unlimited prompt.
    while len(partial_summaries) > group_size:
        reduced = []
        for start in range(0, len(partial_summaries), group_size):
            batch = partial_summaries[start:start + group_size]
            result = (reduce_prompt | llm).invoke({
                "summaries": "\n\n".join(batch)
            })
            reduced.append(result.content)
        partial_summaries = reduced

    final = (reduce_prompt | llm).invoke({
        "summaries": "\n\n".join(partial_summaries)
    })
    return final.content
