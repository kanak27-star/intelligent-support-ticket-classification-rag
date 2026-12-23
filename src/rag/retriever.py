"""
Retrieve similar support tickets using FAISS or lightweight TF-IDF.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TicketRetriever:
    """Retrieve similar tickets using FAISS or lightweight TF-IDF."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        lightweight: bool = False,
    ):
        if persist_directory is None:
            persist_directory = (
                Path(settings.PROJECT_ROOT)
                / settings.DATA_EMBEDDINGS_PATH
                / "faiss_db"
            )

        self.persist_directory = Path(persist_directory)
        self.lightweight = lightweight

        metadata_path = self.persist_directory / "ticket_metadata.csv"

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Ticket metadata not found: {metadata_path}"
            )

        self.metadata = pd.read_csv(metadata_path).fillna("")

        if lightweight:
            from sklearn.feature_extraction.text import TfidfVectorizer

            logger.info("Building lightweight TF-IDF ticket retriever...")
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=100000,
                sublinear_tf=True,
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(
                self.metadata["clean_text"].astype(str)
            )
            logger.info(
                "TF-IDF retriever ready with %s tickets.",
                len(self.metadata),
            )
            return

        import faiss
        from sentence_transformers import SentenceTransformer

        index_path = self.persist_directory / "ticket_faiss.index"

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")

        self.index = faiss.read_index(str(index_path))

        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                "FAISS index and metadata have different record counts."
            )

        if self.index.d != settings.VECTOR_DIMENSION:
            raise ValueError(
                f"Index dimension {self.index.d} does not match "
                f"VECTOR_DIMENSION {settings.VECTOR_DIMENSION}"
            )

        logger.info("Loading Sentence Transformer...")
        self.embedding_model = SentenceTransformer(
            settings.MODEL_NAME,
            device="cpu",
        )

        model_dimension = (
            self.embedding_model.get_sentence_embedding_dimension()
        )

        if model_dimension != self.index.d:
            raise ValueError(
                f"Model dimension {model_dimension} does not match "
                f"FAISS dimension {self.index.d}"
            )

        logger.info(
            "FAISS retriever ready with %s tickets.",
            self.index.ntotal,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        filter_category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if self.lightweight:
            query_vector = self.vectorizer.transform([query])
            scores = (
                self.tfidf_matrix @ query_vector.T
            ).toarray().ravel()

            indices = np.argsort(scores)[::-1]
            results = []

            for idx in indices:
                score = float(scores[idx])

                if score < score_threshold:
                    break

                row = self.metadata.iloc[int(idx)]
                category = str(row["category"])

                if filter_category and category != filter_category:
                    continue

                document = str(row["clean_text"])

                results.append({
                    "id": str(idx),
                    "score": score,
                    "metadata": {
                        "category": category,
                        "clean_text": document[:500],
                        "embedding_index": int(idx),
                    },
                    "document": document,
                })

                if len(results) >= top_k:
                    break

            return results

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        search_count = (
            self.index.ntotal if filter_category
            else min(top_k, self.index.ntotal)
        )

        scores, indices = self.index.search(
            np.ascontiguousarray(query_embedding),
            search_count,
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            score = float(score)

            if score < score_threshold:
                continue

            row = self.metadata.iloc[int(idx)]
            category = str(row["category"])

            if filter_category and category != filter_category:
                continue

            document = str(row["clean_text"])

            results.append({
                "id": str(idx),
                "score": score,
                "metadata": {
                    "category": category,
                    "clean_text": document[:500],
                    "embedding_index": int(idx),
                },
                "document": document,
            })

            if len(results) >= top_k:
                break

        return results

    def retrieve_batch(
        self,
        queries: List[str],
        top_k: int = 5,
        score_threshold: float = 0.0,
        filter_category: Optional[str] = None,
    ) -> List[List[Dict[str, Any]]]:

        return [
            self.retrieve(
                query,
                top_k=top_k,
                score_threshold=score_threshold,
                filter_category=filter_category,
            )
            for query in queries
        ]


if __name__ == "__main__":
    retriever = TicketRetriever(lightweight=True)
    results = retriever.retrieve(
        "Someone stole my credit card and made unauthorized purchases",
        top_k=3,
    )

    for result in results:
        print(f"\nSimilarity: {result['score']:.4f}")
        print(f"Category: {result['metadata']['category']}")
        print(f"Ticket: {result['document'][:200]}")
