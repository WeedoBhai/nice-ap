"""Chat with your PDF - a simple RAG app using Streamlit + the Groq API.

How it works (Retrieval-Augmented Generation):
  1. Read the PDF page by page and cut the text into ~1,000-character chunks.
  2. For each question, find the chunks that best match it (TF-IDF similarity).
  3. Send only those chunks + the question to a Groq model, which answers
     using ONLY that text and cites the page numbers.
"""
import io

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")

CHUNK_SIZE = 1000                      # characters per chunk
DEFAULT_MODEL = "llama-3.3-70b-versatile"
# Groq also lists speech, safety and tool-using models; they are not plain chat models.
NOT_CHAT = ("whisper", "tts", "guard", "orpheus", "embed", "compound")
NOT_FOUND = "I couldn't find the answer to that in the uploaded PDF."

SYSTEM_PROMPT = (
    "You answer questions using ONLY the PDF excerpts given by the user. "
    "Each excerpt starts with its page number like [Page 3]. "
    "Always mention the page number(s) you used, e.g. (page 3). "
    "If the excerpts do not contain the answer, reply exactly: " + NOT_FOUND +
    " Never guess and never use outside knowledge."
)


# ---------- Helper functions ----------
def get_api_key():
    """Read the key from Streamlit secrets (never hard-coded in the code)."""
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:          # no secrets file / no secrets configured
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def list_chat_models(api_key):
    """Ask Groq which models exist right now, so the list is always current."""
    models = Groq(api_key=api_key).models.list().data
    ids = [m.id for m in models
           if getattr(m, "active", True) and not any(w in m.id.lower() for w in NOT_CHAT)]
    return sorted(ids)


@st.cache_data(show_spinner="Reading your PDF...")
def read_pdf(pdf_bytes):
    """Return a list of chunks, each remembering the page it came from."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())   # tidy whitespace
        for start in range(0, len(text), CHUNK_SIZE):
            chunks.append({"page": page_number, "text": text[start:start + CHUNK_SIZE]})
    return chunks


def build_index(chunks):
    """Turn every chunk into a TF-IDF vector so we can compare it to questions."""
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return vectorizer, matrix


def search(question, top_k):
    """Return the top_k chunks whose words best match the question."""
    question_vector = st.session_state.vectorizer.transform([question])
    scores = cosine_similarity(question_vector, st.session_state.matrix).ravel()
    best = scores.argsort()[::-1][:top_k]
    return [st.session_state.chunks[i] for i in best if scores[i] > 0]  # skip 0-score chunks


def ask_groq(client, model, temperature, question, hits):
    """Send the question + the retrieved chunks to the chosen Groq model."""
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in hits)
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[-6:]]        # a little memory
    messages = ([{"role": "system", "content": SYSTEM_PROMPT}] + history +
                [{"role": "user", "content": f"PDF excerpts:\n{context}\n\nQuestion: {question}"}])
    reply = client.chat.completions.create(model=model, messages=messages,
                                           temperature=temperature)
    return reply.choices[0].message.content


def show_sources(hits):
    """Expandable box showing exactly which PDF text was sent to the model."""
    pages = sorted({c["page"] for c in hits})
    with st.expander("Pages used: " + ", ".join(map(str, pages))):
        for c in hits:
            st.markdown(f"**Page {c['page']}**")
            st.caption(c["text"])


# ---------- Page layout ----------
st.title("📄 Chat with your PDF")
st.write("Upload a PDF, pick a Groq model, and ask questions. Answers come only from your PDF.")

api_key = get_api_key()
if not api_key:
    st.error("🔑 The Groq API key is missing. Add `GROQ_API_KEY` in Streamlit "
             "**Settings → Secrets** (or `.streamlit/secrets.toml` when running locally).")
    st.stop()

# Sidebar: PDF upload and settings
with st.sidebar:
    st.header("Settings")
    pdf_file = st.file_uploader("Upload a PDF", type="pdf")
    try:
        models = list_chat_models(api_key)
    except Exception:
        st.error("Could not load the model list from Groq. Please check your API key.")
        st.stop()
    default_index = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
    model = st.selectbox("Groq model", models, index=default_index)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1,
                            help="Low values give more factual answers.")
    top_k = st.slider("Text chunks per question", 1, 8, 4)
    if st.button("Clear chat"):
        st.session_state.messages = []

if pdf_file is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# A new PDF means a fresh chat and a fresh search index
pdf_id = (pdf_file.name, pdf_file.size)
if st.session_state.get("pdf_id") != pdf_id:
    try:
        chunks = read_pdf(pdf_file.getvalue())
        if not any(c["text"].strip() for c in chunks):
            raise ValueError("no text")
        st.session_state.chunks = chunks
        st.session_state.vectorizer, st.session_state.matrix = build_index(chunks)
    except Exception:
        st.session_state.pop("pdf_id", None)
        st.warning("⚠️ I couldn't find any readable text in this PDF. It may be a scanned "
                   "image, empty or password-protected. Please try a text-based PDF.")
        st.stop()
    st.session_state.pdf_id = pdf_id
    st.session_state.messages = []

st.success(f"Loaded **{pdf_file.name}**: {len(st.session_state.chunks)} text chunks.")

# ---------- Chat ----------
st.session_state.setdefault("messages", [])
for m in st.session_state.messages:                  # replay earlier messages
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if question := st.chat_input("Ask a question about your PDF"):
    with st.chat_message("user"):
        st.markdown(question)
    hits = search(question, top_k)
    with st.chat_message("assistant"):
        if not hits:                                 # nothing matched: don't guess
            answer = NOT_FOUND
        else:
            try:
                with st.spinner("Thinking..."):
                    answer = ask_groq(Groq(api_key=api_key), model, temperature, question, hits)
            except Exception as err:
                st.error(f"Groq returned an error: {err}")
                st.stop()
        st.markdown(answer)
        if hits:
            show_sources(hits)
    st.session_state.messages += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": answer, "sources": hits}]
