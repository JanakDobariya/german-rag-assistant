#!/bin/sh
# First start: download the regulations, chunk them and build the vector store.
# The data lives in a volume, so later starts skip this.
set -e
if [ ! -f data/processed/chroma_db/chroma.sqlite3 ]; then
  echo "First start: preparing documents and vector store ..."
  python -m src.download_docs
  python -m src.ingest
  python -m src.vector_store build
fi
exec streamlit run app.py --server.address=0.0.0.0 --server.port=8501
