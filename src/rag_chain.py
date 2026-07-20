import os
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from .vector_store import get_vector_store

def get_llm():
    """Returns the Gemini LLM with specific parameters."""
    if not os.environ.get("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY environment variable is not set")
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,            # Controls randomness (lower = more deterministic)
        max_output_tokens=2048,     # Maximum length of the generated response
        top_p=0.8,                  # Nucleus sampling
        top_k=40                    # Top-K sampling
    )

def get_qa_chain():
    """Sets up the RAG chain for answering questions."""
    llm = get_llm()
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    template = """
    You are an expert assistant providing detailed answers based on the following video content.
    Use the following pieces of retrieved context to answer the question.
    If you don't know the answer based on the context, just say that you don't know.

    Relevant Video Context: {context}

    Based on the above context, please answer the following question:
    Question: {input}

    Answer:
    """
    prompt = PromptTemplate.from_template(template)
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    return retrieval_chain

def answer_question(question: str) -> str:
    """Answers a question using the RAG chain."""
    chain = get_qa_chain()
    response = chain.invoke({"input": question})
    return response["answer"]

def generate_summary() -> str:
    """Generates a comprehensive summary of the transcript."""
    llm = get_llm()
    vector_store = get_vector_store()
    
    # Retrieve top chunks (for a basic summary without sending entire large transcripts)
    docs = vector_store.similarity_search("summary overview main points", k=10)
    context = "\n".join([doc.page_content for doc in docs])
    
    prompt = f"""
    You are an AI assistant tasked with summarizing YouTube video transcripts. Provide concise, informative summaries that capture the main points of the video content.

    Instructions:
    1. Summarize the transcript in a single concise paragraph.
    2. Focus purely on the spoken content of the video.

    Please summarize the following YouTube video transcript:

    {context}
    
    Summary:
    """
    response = llm.invoke(prompt)
    return response.content
