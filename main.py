import streamlit as st
import os
import time
import hashlib

from modules.pdf_loader import load_pdf
from modules.chunker import chunk_text
from modules.embedder import Embedder
from modules.retriever import FaissRetriever
from modules.chat import RAGChat
from utils.helpers import ensure_dir

# ---------------- Config ----------------
UPLOAD_DIR = "file/uploads"
VECTOR_DIR = "data/vector_store"
EMBED_DIM = 384

ensure_dir(UPLOAD_DIR)
ensure_dir(VECTOR_DIR)

# ---------------- Streamlit Config ----------------
st.set_page_config(
    page_title="Chat with PDF (RAG + Gemini)",
    layout="wide"
)

st.title("📚 Chat with Your PDF")
st.caption("Upload • Index • Ask — powered by FAISS & Gemini")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("🔐 Configuration")

    api_key = st.text_input(
        "Enter Gemini API Key",
        type="password",
        placeholder="AIza..."
    )

    if api_key:
        masked = api_key[:4] + "*" * (len(api_key) - 8) + api_key[-4:]
        st.success(f"✅ API Key loaded: `{masked}`")
    else:
        st.warning("⚠️ API key not provided")

    st.divider()
    st.markdown("### 📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"]
    )

# ---------------- Handle Upload ----------------
pdf_path = None
vector_path = None

if uploaded_file:
    file_bytes = uploaded_file.read()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    pdf_path = os.path.join(UPLOAD_DIR, f"{file_hash}.pdf")
    vector_path = os.path.join(VECTOR_DIR, f"{file_hash}.faiss")

    if not os.path.exists(pdf_path):
        with open(pdf_path, "wb") as f:
            f.write(file_bytes)

    st.success(f"📄 PDF uploaded: `{uploaded_file.name}`")

# ---------------- Indexing ----------------
st.subheader("📌 Step 1: Index PDF")

if st.button("📖 Index Uploaded PDF"):
    if not pdf_path:
        st.error("❌ Please upload a PDF first.")
    else:
        progress = st.progress(0)
        status = st.empty()

        status.info("📄 Reading PDF...")
        text = load_pdf(pdf_path)
        progress.progress(20)
        time.sleep(0.2)

        status.info("✂️ Chunking text...")
        chunks = chunk_text(text)
        progress.progress(40)
        time.sleep(0.2)

        status.info("🧠 Initializing embedding model...")
        embedder = Embedder()
        progress.progress(55)
        time.sleep(0.2)

        status.info("📐 Generating embeddings...")
        embeddings = embedder.embed(chunks)
        progress.progress(75)
        time.sleep(0.2)

        status.info("🗂️ Building FAISS vector store...")
        retriever = FaissRetriever(
            dim=EMBED_DIM,
            index_path=vector_path
        )
        retriever.add(embeddings, chunks)
        progress.progress(100)
        time.sleep(0.2)

        status.success("✅ PDF indexed successfully!")
        st.success(f"📦 Total chunks indexed: {len(chunks)}")

# ---------------- Query ----------------
st.subheader("💬 Step 2: Ask Questions")

query = st.text_input(
    "Ask a question from the uploaded PDF",
    placeholder="What is the main contribution of this paper?"
)

if query:
    if not api_key:
        st.error("❌ Please provide a Gemini API key.")
    elif not vector_path or not os.path.exists(vector_path):
        st.error("❌ Please index the PDF first.")
    else:
        with st.spinner("🔍 Retrieving relevant context..."):
            embedder = Embedder()
            retriever = FaissRetriever(
                dim=EMBED_DIM,
                index_path=vector_path
            )
            query_emb = embedder.embed([query])[0]
            contexts = retriever.search(query_emb, top_k=5)

        with st.spinner("🤖 Initializing Gemini model..."):
            chat = RAGChat(api_key)

        with st.spinner("🧠 Generating answer..."):
            answer = chat.answer(query, contexts)

        st.markdown("### ✅ Answer")
        st.write(answer)

        with st.expander("🔎 Retrieved Context (Debug View)"):
            for i, ctx in enumerate(contexts):
                st.markdown(f"**Chunk {i + 1}**")
                st.write(ctx)

# import streamlit as st
# import os
# import time

# from modules.pdf_loader import load_pdf
# from modules.chunker import chunk_text
# from modules.embedder import Embedder
# from modules.retriever import FaissRetriever
# from modules.chat import RAGChat
# from utils.helpers import ensure_dir

# # ---------------- Config ----------------
# VECTOR_DIR = "data/vector_store"
# VECTOR_PATH = f"{VECTOR_DIR}/index.faiss"
# PDF_PATH = "file/harrypotter.pdf"
# EMBED_DIM = 384

# ensure_dir(VECTOR_DIR)

# # ---------------- Helper ----------------
# def embeddings_exist():
#     return os.path.exists(VECTOR_PATH) and os.path.exists(VECTOR_PATH + ".pkl")

# # ---------------- Streamlit Page Config ----------------
# st.set_page_config(
#     page_title="Chat with PDF (RAG + Gemini)",
#     layout="wide"
# )

# st.title("📚 Chat with Your Book (RAG + Gemini)")
# st.caption("FAISS • Sentence Transformers • Google Gemini")

# # ---------------- Sidebar ----------------
# with st.sidebar:
#     st.header("🔐 Configuration")
#     api_key = st.text_input(
#         "Enter Gemini API Key",
#         type="password",
#         placeholder="AIza..."
#     )

#     if api_key:
#         masked = api_key[:4] + "*" * (len(api_key) - 8) + api_key[-4:]
#         st.success(f"✅ API Key loaded: `{masked}`")
#     else:
#         st.warning("⚠️ API key not provided")

#     st.divider()
#     st.markdown("**PDF in use:**")
#     st.code(PDF_PATH)

#     st.divider()
#     if embeddings_exist():
#         st.success("📦 Embeddings found — ready to chat")
#     else:
#         st.warning("📦 No embeddings found — indexing required")

# # ---------------- Indexing Section ----------------
# st.subheader("📌 Step 1: Index the Book")

# if embeddings_exist():
#     st.info("✅ This book is already indexed. You can directly ask questions.")
# else:
#     if st.button("📖 Load & Index Book"):
#         progress = st.progress(0)
#         status = st.empty()

#         status.info("📄 Loading PDF...")
#         text = load_pdf(PDF_PATH)
#         progress.progress(20)
#         time.sleep(0.3)

#         status.info("✂️ Chunking text...")
#         chunks = chunk_text(text)
#         progress.progress(40)
#         time.sleep(0.3)

#         status.info("🧠 Initializing embedding model...")
#         embedder = Embedder()
#         progress.progress(55)
#         time.sleep(0.3)

#         status.info("📐 Generating embeddings...")
#         embeddings = embedder.embed(chunks)
#         progress.progress(75)
#         time.sleep(0.3)

#         status.info("🗂️ Building FAISS vector store...")
#         retriever = FaissRetriever(
#             dim=EMBED_DIM,
#             index_path=VECTOR_PATH
#         )
#         retriever.add(embeddings, chunks)
#         progress.progress(100)
#         time.sleep(0.3)

#         status.success("✅ Book indexed successfully!")
#         st.success(f"📦 Total chunks indexed: {len(chunks)}")

# # ---------------- Query Section ----------------
# st.subheader("💬 Step 2: Ask Questions")

# query = st.text_input(
#     "Ask a question from the book",
#     placeholder="Who is Harry Potter's mentor?"
# )

# if query:
#     if not api_key:
#         st.error("❌ Please provide a Gemini API key.")
#     elif not embeddings_exist():
#         st.error("❌ Please index the book first.")
#     else:
#         with st.spinner("🔍 Retrieving relevant context..."):
#             embedder = Embedder()
#             retriever = FaissRetriever(
#                 dim=EMBED_DIM,
#                 index_path=VECTOR_PATH
#             )
#             query_emb = embedder.embed([query])[0]
#             contexts = retriever.search(query_emb, top_k=5)

#         with st.spinner("🤖 Initializing Gemini model..."):
#             chat = RAGChat(api_key)

#         with st.spinner("🧠 Generating answer..."):
#             answer = chat.answer(query, contexts)

#         st.markdown("### ✅ Answer")
#         st.write(answer)

#         # -------- Context Transparency --------
#         with st.expander("🔎 Evidence Used (Retrieved Context)"):
#             for i, ctx in enumerate(contexts):
#                 st.markdown(f"**Context {i + 1}**")
#                 st.write(ctx)
