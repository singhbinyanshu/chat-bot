import os
import streamlit as st
import numpy as np

from dotenv import load_dotenv
from pypdf import PdfReader
from groq import Groq, AuthenticationError, RateLimitError, APIError
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


# Page configuration
st.set_page_config(
    page_title="ResumeRAG AI",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()


# Groq API Configuration
key = os.getenv("GROQ_API_KEY") or st.sidebar.text_input(
    "Groq API Key",
    type="password"
)

if not key.strip():
    st.info("Enter your Groq API key in the sidebar.")
    st.stop()

client = Groq(api_key=key.strip())


# Header
st.title("🤖 ResumeRAG Assistant")
st.subheader("Your Personal AI Resume Chatbot")
st.write("Upload your resume and ask questions using AI.")

st.caption(
    "Search runs locally. Your question and matching "
    "resume text are sent to Groq."
)


# Sidebar
with st.sidebar:
    st.title("ResumeRAG")
    st.write("📄 Resume Analysis")
    st.write("🧠 Smart Search")
    st.write("💬 AI Chat")
    st.divider()
    st.caption("Powered by Groq")


# Extract text from PDF
def extract_text(pdf):
    return " ".join(
        p.extract_text() or ""
        for p in PdfReader(pdf).pages
    )


# Divide text into chunks
def chunk_text(text, size=120, overlap=20):

    words = text.split()

    return [
        " ".join(words[i:i + size])
        for i in range(0, len(words), size - overlap)
    ]


# Load local embedding model
@st.cache_resource
def get_model():
    return ONNXMiniLM_L6_V2()


# Generate embeddings
def embed(texts):

    model = get_model()

    return np.array(model(texts))


# Clear previous resume data
def clear_resume():

    for name in (
        "chunks",
        "embeddings",
        "processed",
        "messages"
    ):
        st.session_state.pop(name, None)


# Resume Upload
st.divider()

st.header("📤 Upload Your Resume")

pdf = st.file_uploader(
    "Choose PDF Resume",
    type="pdf",
    on_change=clear_resume
)


# Process Resume
if pdf and st.button("🚀 Process Resume"):

    pdf.seek(0)

    text = extract_text(pdf)

    if not text.strip():
        st.error("No readable text found!")
        st.stop()

    st.session_state.chunks = chunk_text(text)

    st.session_state.embeddings = embed(
        st.session_state.chunks
    )

    st.session_state.processed = True

    st.session_state.messages = []

    st.success("Resume processed successfully!")


# Chat Assistant
if st.session_state.get("processed", False):

    st.divider()

    st.header("💬 AI Chat Assistant")


    # Display previous messages
    for m in st.session_state.get("messages", []):

        st.chat_message(
            m["role"]
        ).write(m["content"])


    # Take user question
    if question := st.chat_input(
        "Ask about your resume..."
    ):

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        st.chat_message("user").write(question)


        # Handle greetings
        if question.lower().strip() in [
            "hi", "hello", "hey", "hii"
        ]:

            answer = (
                "Hello! 👋 I am your Resume Assistant. "
                "Ask me anything!"
            )

        else:

            # Generate question embedding
            q = embed([question])[0]

            docs = st.session_state.embeddings


            # Cosine similarity
            scores = np.dot(docs, q) / (
                np.linalg.norm(docs, axis=1)
                * np.linalg.norm(q)
                + 1e-10
            )


            # Retrieve relevant chunks
            top = np.argsort(scores)[-7:][::-1]

            context = "\n".join(
                st.session_state.chunks[i]
                for i in top
            )


            # Create prompt
            prompt = f"""
You are a friendly Resume AI Assistant.

Answer using only the resume context.
Never invent personal information.
If information is missing, say it is not
mentioned in the resume.

Keep answers simple and interview-friendly.

Resume Context:
{context}

Question:
{question}

Answer:
"""


            # Generate answer using Groq API
            try:

                r = client.chat.completions.create(

                    model="openai/gpt-oss-120b",

                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                )

                answer = (
                    r.choices[0].message.content
                    or "Unable to generate answer."
                )


            except AuthenticationError:

                answer = "Invalid Groq API key."


            except RateLimitError:

                answer = (
                    "Groq rate limit reached. "
                    "Please try again later."
                )


            except APIError:

                answer = (
                    "Groq request failed. "
                    "Check your internet connection "
                    "and model access."
                )


        # Display AI response
        st.chat_message("assistant").write(answer)


        # Store AI response
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


# Footer
st.divider()

st.caption("❤️ ResumeRAG | Powered by Groq")