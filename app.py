
import os
import hashlib
from io import BytesIO

import numpy as np
import streamlit as st

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq


# --------------------------------------------------
# 1. STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📄",
    layout="wide"
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY is missing. "
        "Please add it to the .env file."
    )
    st.stop()

groq_client = Groq(
    api_key=GROQ_API_KEY
)


# --------------------------------------------------
# 2. SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_hash" not in st.session_state:
    st.session_state.document_hash = None


# --------------------------------------------------
# 3. LOAD EMBEDDING MODEL
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


embedding_model = load_embedding_model()


# --------------------------------------------------
# 4. EXTRACT TEXT FROM PDF
# --------------------------------------------------

def extract_text_from_pdf(pdf_bytes):

    pdf_reader = PdfReader(
        BytesIO(pdf_bytes)
    )

    extracted_pages = []

    for page in pdf_reader.pages:

        page_text = page.extract_text()

        if page_text and page_text.strip():

            extracted_pages.append(page_text)

    document_text = "\n".join(
        extracted_pages
    )

    return document_text, len(pdf_reader.pages)


# --------------------------------------------------
# 5. SPLIT TEXT INTO CHUNKS
# --------------------------------------------------

def split_text_into_chunks(
    text,
    chunk_size=180,
    chunk_overlap=40
):

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    words = text.split()

    chunks = []

    step_size = chunk_size - chunk_overlap

    for start_index in range(
        0,
        len(words),
        step_size
    ):

        end_index = start_index + chunk_size

        chunk_words = words[
            start_index:end_index
        ]

        chunk_text = " ".join(
            chunk_words
        )

        if chunk_text.strip():

            chunks.append(chunk_text)

    return chunks


# --------------------------------------------------
# 6. CREATE CHUNK EMBEDDINGS
# --------------------------------------------------

def create_chunk_embeddings(
    chunks,
    model
):

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )


# --------------------------------------------------
# 7. CREATE NUMPY VECTOR INDEX
# --------------------------------------------------

def create_vector_index(embeddings):

    return np.asarray(
        embeddings,
        dtype=np.float32
    )


# --------------------------------------------------
# 8. PROCESS PDF AND CACHE RESOURCES
# --------------------------------------------------

@st.cache_resource
def process_document(pdf_bytes):

    document_text, page_count = (
        extract_text_from_pdf(pdf_bytes)
    )

    if not document_text.strip():

        raise ValueError(
            "No readable text was found in this PDF. "
            "It may be scanned or image-based."
        )

    document_chunks = split_text_into_chunks(
        document_text
    )

    if not document_chunks:

        raise ValueError(
            "No text chunks could be created."
        )

    chunk_embeddings = create_chunk_embeddings(
        document_chunks,
        embedding_model
    )

    vector_index = create_vector_index(
        chunk_embeddings
    )

    return (
        document_text,
        page_count,
        document_chunks,
        vector_index
    )


# --------------------------------------------------
# 9. RETRIEVE RELEVANT CHUNKS
# --------------------------------------------------

def retrieve_relevant_chunks(
    question,
    model,
    index,
    chunks,
    top_k=3
):

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )

    # Calculate cosine similarity.
    # Both document and question embeddings
    # are normalized.

    scores = np.dot(
        index,
        question_embedding[0]
    )

    actual_top_k = min(
        top_k,
        len(chunks)
    )

    top_indices = np.argsort(
        scores
    )[::-1][:actual_top_k]

    relevant_chunks = []

    for chunk_index in top_indices:

        relevant_chunks.append(
            chunks[chunk_index]
        )

    return relevant_chunks


# --------------------------------------------------
# 10. GENERATE ANSWER USING GROQ
# --------------------------------------------------

def generate_answer(
    question,
    relevant_chunks,
    client,
    model_name
):

    context = "\n\n".join(
        relevant_chunks
    )

    system_prompt = """
You are a document question-answering assistant.

Answer the user's question using only the context
provided from the uploaded document.

If the answer is not available in the context, say:
"I could not find that information in the document."

Do not use outside knowledge.

Keep the answer clear and concise.
"""

    user_prompt = f"""
Document context:

{context}

Question:

{question}
"""

    response = client.chat.completions.create(

        model=model_name,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0
    )

    answer = response.choices[0].message.content

    return answer or ""


# --------------------------------------------------
# 11. MAIN APPLICATION
# --------------------------------------------------

st.title("📄 RAG Document Chatbot")

st.write(
    "Upload a PDF document and ask questions "
    "based on its content."
)

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)


if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    if st.session_state.document_hash != current_hash:

        st.session_state.messages = []

        st.session_state.document_hash = current_hash

    st.success(
        f"Uploaded successfully: {uploaded_file.name}"
    )

    try:

        with st.spinner(
            "Processing your document..."
        ):

            (
                document_text,
                page_count,
                document_chunks,
                vector_index
            ) = process_document(pdf_bytes)

        st.success(
            "Document processed successfully!"
        )

    except Exception as error:

        st.error(
            f"Unable to process PDF: {error}"
        )

        st.stop()

    # --------------------------------------------------
    # 12. DOCUMENT STATISTICS
    # --------------------------------------------------

    word_count = len(
        document_text.split()
    )

    chunk_count = len(
        document_chunks
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Pages",
        page_count
    )

    col2.metric(
        "Total Words",
        word_count
    )

    col3.metric(
        "Total Chunks",
        chunk_count
    )

    # --------------------------------------------------
    # 13. DOCUMENT PREVIEW
    # --------------------------------------------------

    with st.expander("Preview extracted text"):

        st.text_area(
            "Extracted PDF Text",
            document_text,
            height=250,
            disabled=True
        )

    # --------------------------------------------------
    # 14. DISPLAY CHAT HISTORY
    # --------------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

    # --------------------------------------------------
    # 15. ASK QUESTIONS
    # --------------------------------------------------

    user_question = st.chat_input(
        "Ask a question about your document"
    )

    if user_question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):

            st.markdown(
                user_question
            )

        try:

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching the document..."
                ):

                    relevant_chunks = retrieve_relevant_chunks(
                        user_question,
                        embedding_model,
                        vector_index,
                        document_chunks,
                        top_k=3
                    )

                    answer = generate_answer(
                        user_question,
                        relevant_chunks,
                        groq_client,
                        GROQ_MODEL
                    )

                if not answer.strip():

                    st.error(
                        "The model returned an empty response."
                    )

                    st.stop()

                st.markdown(answer)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

        except Exception as error:

            st.error(
                "Unable to generate an answer. "
                "Please check your API key, model "
                "configuration and internet connection."
            )

            st.caption(str(error))
