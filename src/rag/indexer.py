
"""
Build a FAISS vector index from precomputed support ticket embeddings.
"""

import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_faiss_index(
    embeddings_path=None,
    metadata_path=None,
    persist_directory=None,
):
    embeddings_path = Path(
        embeddings_path or PROJECT_ROOT / settings.DATA_EMBEDDINGS_PATH / "ticket_embeddings.npy"
    )
    metadata_path = Path(
        metadata_path or PROJECT_ROOT / settings.DATA_EMBEDDINGS_PATH / "ticket_metadata.csv"
    )
    persist_directory = Path(
        persist_directory or PROJECT_ROOT / settings.DATA_EMBEDDINGS_PATH / "faiss_db"
    )

    if not embeddings_path.exists():
        raise FileNotFoundError(f"Embeddings not found: {embeddings_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    logger.info("Loading embeddings...")
    embeddings = np.load(embeddings_path, allow_pickle=False)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    logger.info(f"Embedding shape: {embeddings.shape}")

    metadata = pd.read_csv(metadata_path)

    if len(embeddings) != len(metadata):
        raise ValueError(
            f"Embedding/metadata count mismatch: "
            f"{len(embeddings)} vs {len(metadata)}"
        )

    required_columns = {"category", "clean_text"}
    missing = required_columns - set(metadata.columns)

    if missing:
        raise ValueError(f"Metadata missing columns: {missing}")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    # Embeddings were generated with normalize_embeddings=True.
    # Inner product therefore gives cosine similarity.
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(np.ascontiguousarray(embeddings))

    persist_directory.mkdir(parents=True, exist_ok=True)

    index_path = persist_directory / "ticket_faiss.index"
    metadata_output = persist_directory / "ticket_metadata.csv"

    faiss.write_index(index, str(index_path))
    metadata.to_csv(metadata_output, index=False)

    logger.info(f"FAISS index contains {index.ntotal:,} vectors")
    logger.info(f"Index saved to: {index_path}")
    logger.info(f"Metadata saved to: {metadata_output}")

    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=str)
    parser.add_argument("--metadata", type=str)
    parser.add_argument("--persist-dir", type=str)
    args = parser.parse_args()

    build_faiss_index(
        embeddings_path=args.embeddings,
        metadata_path=args.metadata,
        persist_directory=args.persist_dir,
    )
