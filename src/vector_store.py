"""Phase 3: embed the chunks and store them in a Chroma vector database.

Run from the project root:
    python -m src.vector_store build                                   # embed + store all chunks
    python -m src.vector_store search "Wie oft darf ich eine Prüfung wiederholen?"

The embedding model (multilingual-e5-base) runs locally through ONNX Runtime -
free, offline after the first download, and no PyTorch needed.
multilingual-e5 understands German and English, so a German question can
find a German passage and vice versa.
"""
import argparse
import json

import chromadb

from src.config import DATA_PROCESSED
from src.ingest import CHUNKS_FILE

CHROMA_DIR = DATA_PROCESSED / "chroma_db"
COLLECTION = "trier_docs"

_model = None

DEMO_QUESTIONS = [
    "Wie oft darf ich eine Prüfung wiederholen?",
    "Wie lange ist die Bearbeitungszeit der Masterarbeit?",
    "How is the final grade calculated?",
    "Can credits from another university be recognized?",
]


def get_model():
    """Load the ONNX embedding model once (first call downloads ~1 GB)."""
    global _model
    if _model is None:
        from src.embeddings import OnnxEmbedder
        _model = OnnxEmbedder()
    return _model


# e5 models are trained with these prefixes - leaving them out hurts retrieval.
def as_passage(text: str) -> str:
    return f"passage: {text}"


def as_query(text: str) -> str:
    return f"query: {text}"


def embed(texts: list[str]) -> list[list[float]]:
    # normalize -> vectors have length 1, so distance ranking equals cosine similarity
    return get_model().encode(texts, show_progress=len(texts) > 10).tolist()


def l2_to_cosine(squared_l2: float) -> float:
    """Chroma returns squared L2 distance; for unit vectors cos = 1 - d/2."""
    return 1 - squared_l2 / 2


def get_collection(client: chromadb.ClientAPI):
    return client.get_or_create_collection(COLLECTION)


def load_chunks() -> list[dict]:
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"{CHUNKS_FILE} not found. Run: python -m src.ingest")
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build() -> None:
    chunks = load_chunks()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:  # start fresh so re-running never leaves stale chunks behind
        client.delete_collection(COLLECTION)
    except Exception:  # noqa: BLE001 - collection didn't exist yet
        pass
    collection = get_collection(client)

    print(f"Embedding {len(chunks)} chunks ...")
    vectors = embed([as_passage(c["text"]) for c in chunks])
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        # Chroma metadata must be flat (no lists), so sections become a string.
        metadatas=[
            {"file_name": c["file_name"], "page": c["page"], "sections": ", ".join(c["sections"])}
            for c in chunks
        ],
    )
    print(f"Stored {collection.count()} chunks in {CHROMA_DIR}")


def search(question: str, k: int = 3) -> list[dict]:
    """Return the k most similar chunks with their metadata and a similarity score."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = get_collection(client)
    if collection.count() == 0:
        raise RuntimeError("Vector store is empty. Run: python -m src.vector_store build")
    result = collection.query(query_embeddings=embed([as_query(question)]), n_results=k)
    return [
        {
            "chunk_id": chunk_id,
            "text": text,
            "score": round(l2_to_cosine(distance), 3),
            **metadata,
        }
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or query the vector store.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="embed all chunks and store them")
    search_parser = sub.add_parser("search", help="find the chunks most similar to a question")
    search_parser.add_argument("question")
    search_parser.add_argument("-k", type=int, default=3)
    sub.add_parser("demo", help="run a few preset German and English questions")
    args = parser.parse_args()

    def show(question: str, k: int = 3) -> None:
        print("\n" + "#" * 80 + f"\nQUESTION: {question}\n" + "#" * 80)
        for rank, hit in enumerate(search(question, k), start=1):
            print(f"\n#{rank}  score {hit['score']}  |  {hit['file_name']}  page {hit['page']}  |  {hit['sections'] or 'no section'}")
            print("-" * 80)
            print(hit["text"][:600] + ("..." if len(hit["text"]) > 600 else ""))

    if args.command == "build":
        build()
    elif args.command == "search":
        show(args.question, args.k)
    else:
        for question in DEMO_QUESTIONS:
            show(question)
