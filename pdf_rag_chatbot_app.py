"""
PDF Question Answering System - RAG Project
Using Streamlit + LangChain + ChromaDB + Ollama

Before running this file:
1. Install Ollama from https://ollama.com
2. Pull models:
   ollama pull llama3
   ollama pull nomic-embed-text
3. Install dependencies:
   pip install streamlit langchain langchain-community langchain-ollama chromadb pypdf
4. Run app:
   streamlit run app.py
"""

import os
import tempfile
from typing import List

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# -----------------------------
# App Configuration
# -----------------------------

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)

PERSIST_DIR = "vectorstore"
COLLECTION_NAME = "pdf_rag_collection"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3"


# -----------------------------
# Helper Functions
# -----------------------------

def save_uploaded_file(uploaded_file) -> str:
    """
    Saves the uploaded PDF temporarily and returns its file path.
    """
    temp_dir = tempfile.mkdtemp()
    file_path = os.path.join(temp_dir, uploaded_file.name)

    with open(file_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    return file_path


def load_pdf(file_path: str) -> List[Document]:
    """
    Loads PDF pages as LangChain Document objects.
    """
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Splits PDF text into smaller chunks for better retrieval.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


def get_embeddings():
    """
    Creates Ollama embedding model.
    Make sure you have run: ollama pull nomic-embed-text
    """
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return embeddings


def create_vectorstore(chunks: List[Document]) -> Chroma:
    """
    Creates a Chroma vector database from document chunks.
    """
    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR
    )

    return vectorstore


def load_existing_vectorstore() -> Chroma:
    """
    Loads existing vector database from disk.
    """
    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR
    )

    return vectorstore


def format_docs(docs: List[Document]) -> str:
    """
    Formats retrieved documents into readable context.
    """
    formatted_text = []

    for i, doc in enumerate(docs, start=1):
        page_number = doc.metadata.get("page", "Unknown")
        source = doc.metadata.get("source", "Unknown")

        formatted_text.append(
            f"Source {i}\n"
            f"Page: {page_number}\n"
            f"File: {source}\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n".join(formatted_text)


def get_llm():
    """
    Creates local Ollama LLM.
    Make sure you have run: ollama pull llama3
    """
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0.2
    )
    return llm


def answer_question(vectorstore: Chroma, question: str, k: int = 4):
    """
    Retrieves relevant chunks and generates an answer using Llama3.
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    retrieved_docs = retriever.invoke(question)
    context = format_docs(retrieved_docs)

    prompt = ChatPromptTemplate.from_template(
        """
        You are a helpful PDF question-answering assistant.

        Answer the user's question using ONLY the context provided below.
        If the answer is not available in the context, say:
        "I could not find this information in the uploaded PDF."

        Do not make up facts.
        Give a clear and simple answer.
        Mention the source page when possible.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )

    llm = get_llm()

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer, retrieved_docs


def clear_vectorstore():
    """
    Deletes local vector database folder.
    """
    if os.path.exists(PERSIST_DIR):
        import shutil
        shutil.rmtree(PERSIST_DIR)


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("📄 PDF Question Answering System")
st.write("Upload a PDF, ask questions, and get answers using RAG with Ollama + ChromaDB.")

with st.sidebar:
    st.header("⚙️ Settings")

    st.write("**Models Used**")
    st.write(f"LLM: `{LLM_MODEL}`")
    st.write(f"Embedding: `{EMBEDDING_MODEL}`")

    top_k = st.slider(
        "Number of chunks to retrieve",
        min_value=1,
        max_value=10,
        value=4
    )

    if st.button("🧹 Clear Vector Database"):
        clear_vectorstore()
        st.success("Vector database cleared. Upload PDF again.")
        st.session_state.pop("vectorstore_ready", None)
        st.session_state.pop("vectorstore", None)


uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if uploaded_file is not None:
    st.success(f"Uploaded successfully: {uploaded_file.name}")

    if st.button("Process PDF"):
        try:
            with st.spinner("Saving PDF..."):
                pdf_path = save_uploaded_file(uploaded_file)

            with st.spinner("Reading PDF..."):
                documents = load_pdf(pdf_path)

            if not documents:
                st.error("No text could be extracted from this PDF.")
            else:
                with st.spinner("Splitting PDF into chunks..."):
                    chunks = split_documents(documents)

                with st.spinner("Creating embeddings and vector database..."):
                    vectorstore = create_vectorstore(chunks)

                st.session_state.vectorstore = vectorstore
                st.session_state.vectorstore_ready = True
                st.session_state.pdf_name = uploaded_file.name

                st.success("PDF processed successfully. You can now ask questions.")
                st.info(f"Pages loaded: {len(documents)} | Chunks created: {len(chunks)}")

        except Exception as e:
            st.error("Something went wrong while processing the PDF.")
            st.exception(e)


if st.session_state.get("vectorstore_ready"):
    st.divider()
    st.subheader("Ask Questions from Your PDF")

    question = st.text_input("Enter your question")

    if st.button("Get Answer"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Searching PDF and generating answer..."):
                    answer, source_docs = answer_question(
                        vectorstore=st.session_state.vectorstore,
                        question=question,
                        k=top_k
                    )

                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "sources": source_docs
                })

                st.subheader("Answer")
                st.write(answer)

                with st.expander("View Retrieved Source Chunks"):
                    for i, doc in enumerate(source_docs, start=1):
                        page = doc.metadata.get("page", "Unknown")
                        st.markdown(f"### Source {i} | Page: {page}")
                        st.write(doc.page_content)

            except Exception as e:
                st.error("Something went wrong while answering the question.")
                st.exception(e)


if st.session_state.chat_history:
    st.divider()
    st.subheader("Chat History")

    for i, chat in enumerate(reversed(st.session_state.chat_history), start=1):
        with st.expander(f"Q{i}: {chat['question']}"):
            st.write("**Answer:**")
            st.write(chat["answer"])


st.divider()
