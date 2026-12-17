"""Rebuild the persisted ChromaDB help-center index and verify metadata filtering."""

from __future__ import annotations

import json

from src.support import (
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    build_chroma_index,
    load_help_center,
    retrieve_dense,
)


def main() -> None:
    docs = load_help_center()
    max_text_len = max(len(d["text"]) for d in docs)
    max_indexed_len = max(len(f"{d['doc_id']}: {d['text']}") for d in docs)

    count, vectors = build_chroma_index(CHROMA_DIR)
    print(f"Embedding model: {EMBEDDING_MODEL_NAME} | dim={vectors.shape[1]} | count={count}")
    print(f"Max policy text length: {max_text_len} chars | Max indexed string length: {max_indexed_len} chars")

    filtered = retrieve_dense(
        "When do I get my money back if I cancel?",
        top_k=3,
        where={"category": "RF"},
        persist_dir=CHROMA_DIR,
    )
    print("Metadata-filtered query (category='RF'):")
    print(json.dumps(filtered, indent=2))


if __name__ == "__main__":
    main()
