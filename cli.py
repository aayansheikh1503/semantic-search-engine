"""Command-line search: python cli.py papers/*.pdf -q "attention mechanism" """
import argparse

from search_engine import SearchIndex
from search_engine.index import sentence_transformer_embedder
from search_engine.pdf_loader import load_pdfs


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search over PDF files")
    parser.add_argument("pdfs", nargs="+", help="PDF files to index")
    parser.add_argument("-q", "--query", help="Search query (omit for interactive mode)")
    parser.add_argument("-k", type=int, default=5, help="Number of results")
    args = parser.parse_args()

    index = SearchIndex(sentence_transformer_embedder())
    index.add(load_pdfs(args.pdfs))
    print(f"Indexed {len(index)} passages from {len(args.pdfs)} file(s).")

    queries = [args.query] if args.query else iter(lambda: input("\nQuery (blank to quit): "), "")
    for query in queries:
        for rank, r in enumerate(index.search(query, args.k), start=1):
            print(f"\n{rank}. {r.chunk.source}, page {r.chunk.page}  (score {r.score:.3f})")
            print("   " + r.chunk.text[:300] + ("..." if len(r.chunk.text) > 300 else ""))


if __name__ == "__main__":
    main()
