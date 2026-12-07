# Semantic Search for Academic PDFs

![tests](https://github.com/aayansheikh1503/semantic-search-engine/actions/workflows/tests.yml/badge.svg)

Search a pile of research papers by **meaning**, not exact keywords. Ask
*"how do transformers handle long sequences?"* and get the passages that answer it,
with the file name and page number, even if they never use those exact words.

<!-- Add after deploying: **Live demo:** https://<your-app>.streamlit.app -->
<!-- Add a screenshot: ![screenshot](docs/screenshot.png) -->

## Features

- Upload several PDFs in the browser and search all of them at once
- Results show the source file, page number and similarity score
- Filter results to selected documents
- Command-line mode for quick searches
- Save and reload an index so PDFs are embedded only once
- Unit tests that run in CI without downloading a model

## How it works

```
PDF ─► extract text per page (pypdf) ─► split into ~120-word chunks, 30-word overlap
     ─► embed each chunk (all-MiniLM-L6-v2, 384-dim) ─► L2-normalise ─► store matrix

query ─► embed ─► dot product with every chunk (= cosine similarity) ─► top-k passages
```

1. **Chunking.** Each page is split into overlapping word windows. Overlap means a
   sentence that falls on a boundary is still found whole in one of the chunks, and
   keeping chunks inside a page lets every result cite its page.
2. **Embeddings.** [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
   maps text to 384-dimensional vectors where similar meanings sit close together.
3. **Search.** Vectors are normalised once at index time, so a single matrix-vector
   product gives cosine similarity for every chunk. Exact search like this is fast
   for tens of thousands of chunks. Past that, swap in an approximate index such as FAISS.

## Run it

```bash
git clone https://github.com/aayansheikh1503/semantic-search-engine.git
cd semantic-search-engine
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py                                # web app
python cli.py papers/*.pdf -q "attention mechanism" # command line
```

The embedding model (~90 MB) downloads on first run.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Tests use a small deterministic stand-in embedder, so they check chunking, ranking,
filtering, page tracking and save/load without needing the model.

## Project structure

```
search_engine/
  pdf_loader.py   PDF text extraction and chunking
  index.py        embedding index, cosine search, save/load
app.py            Streamlit web app
cli.py            command-line interface
tests/            pytest suite
```

## Limitations and next steps

- Scanned PDFs have no text layer and need OCR (e.g. Tesseract) first.
- Add hybrid search (BM25 + embeddings) so exact terms like model names rank well.
- Add a cross-encoder re-ranker for the top results.
- Add answer generation with an LLM over the retrieved passages (RAG).
