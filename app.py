"""Streamlit web app: upload PDFs, then search them by meaning."""
import streamlit as st

from search_engine import SearchIndex, load_pdf
from search_engine.index import DEFAULT_MODEL, sentence_transformer_embedder

st.set_page_config(page_title="Semantic PDF Search", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder():
    return sentence_transformer_embedder(DEFAULT_MODEL)


@st.cache_resource(show_spinner=False)
def build_index(files: tuple[tuple[str, bytes], ...]) -> SearchIndex:
    import io

    index = SearchIndex(get_embedder())
    for name, data in files:
        index.add(load_pdf(io.BytesIO(data), source=name))
    return index


st.title("🔎 Semantic Search for Academic PDFs")
st.caption(
    f"Finds passages by meaning, not exact keywords. Embeddings: `{DEFAULT_MODEL}`, ranked by cosine similarity."
)

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    k = st.slider("Results to show", 1, 20, 5)
    chunk_note = st.empty()

if not uploads:
    st.info("Upload one or more PDFs in the sidebar to start.")
    st.stop()

files = tuple((f.name, f.getvalue()) for f in uploads)
with st.spinner("Reading and embedding PDFs..."):
    index = build_index(files)
chunk_note.caption(f"{len(index)} passages indexed from {len(files)} file(s).")

names = sorted({c.source for c in index.chunks})
selected = st.multiselect("Search in", names, default=names)
query = st.text_input("Ask a question or describe what you're looking for",
                      placeholder="e.g. how does self-attention handle long sequences?")

if query:
    results = index.search(query, k=k, sources=set(selected))
    if not results:
        st.warning("No passages found. Is any text extractable from these PDFs? Scanned PDFs need OCR first.")
    for rank, r in enumerate(results, start=1):
        with st.container(border=True):
            st.markdown(f"**{rank}. {r.chunk.source}**, page {r.chunk.page} &nbsp; `similarity {r.score:.2f}`")
            st.write(r.chunk.text)
