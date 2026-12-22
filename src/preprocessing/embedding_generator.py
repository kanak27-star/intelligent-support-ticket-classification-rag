
"""
Embedding Generator for Support Ticket Classification.

Optimized for CPU-friendly embedding generation using
Sentence Transformers and balanced dataset sampling.
"""

import os
import sys
import gc
import json
import time

from pathlib import Path
from typing import Optional, Tuple, List
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from sentence_transformers import SentenceTransformer

if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer,
        encoding="utf-8",
        errors="replace"
    )

    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer,
        encoding="utf-8",
        errors="replace"
    )

from src.utils.config import settings
from src.utils.logger import get_logger


logger = get_logger(__name__)


class EmbeddingGenerator:
    """Generate optimized embeddings for support ticket data."""

    def __init__(
        self,
        model_name: str = settings.MODEL_NAME,
        batch_size: int = settings.BATCH_SIZE,
        use_gpu: bool = True,
        samples_per_category: int = 4000
    ):
        self.model_name = model_name
        self.use_gpu = use_gpu and torch.cuda.is_available()

        self.batch_size = batch_size or (
            128 if self.use_gpu else 32
        )

        self.samples_per_category = samples_per_category

        self.device = None
        self.model = None
        self.embedding_dim = None

        self.stats = {
            "start_time": None,
            "end_time": None,
            "total_docs": 0,
            "docs_per_second": 0
        }

    def setup_device(self) -> str:
        """Configure CPU or GPU."""

        if self.use_gpu and torch.cuda.is_available():
            self.device = "cuda"

            torch.backends.cudnn.benchmark = True

            gpu_name = torch.cuda.get_device_name(0)

            logger.info(f"Using GPU: {gpu_name}")
            logger.info(f"Batch size: {self.batch_size}")

        else:
            self.device = "cpu"

            self.batch_size = min(self.batch_size, 32)

            logger.info(
                f"Using CPU with batch_size={self.batch_size}"
            )

        return self.device

    def load_model(self):
        """Load the Sentence Transformer model."""

        logger.info(f"Loading model: {self.model_name}")

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device
        )

        self.embedding_dim = (
            self.model.get_sentence_embedding_dimension()
        )

        logger.info(
            f"Embedding dimension: {self.embedding_dim}"
        )

        return self.model

    def load_data(
        self,
        input_path: str
    ) -> Tuple[List[str], pd.DataFrame]:
        """Load and balance the support ticket dataset."""

        logger.info(f"Loading data from {input_path}")

        df = pd.read_csv(input_path)

        if "clean_text" not in df.columns:
            raise ValueError(
                "'clean_text' column not found in input file"
            )

        category_col = None

        for col in ["category", "Issue_Category"]:
            if col in df.columns:
                category_col = col
                break

        if category_col:

            df[category_col] = (
                df[category_col].fillna("unknown")
            )

            sampled_groups = []

            for category, group in df.groupby(
                category_col,
                sort=True
            ):

                sampled = group.sample(
                    n=min(
                        self.samples_per_category,
                        len(group)
                    ),
                    random_state=42
                )

                sampled_groups.append(sampled)

                logger.info(
                    f"{category}: selected {len(sampled):,} records"
                )

            df = pd.concat(
                sampled_groups,
                ignore_index=True
            )

            categories = df[category_col].tolist()

        else:

            logger.warning(
                "Category column not found. Using random sampling."
            )

            df = df.sample(
                n=min(20000, len(df)),
                random_state=42
            ).reset_index(drop=True)

            categories = ["unknown"] * len(df)

        texts = (
            df["clean_text"]
            .fillna("")
            .astype(str)
            .tolist()
        )

        total_texts = len(texts)

        logger.info(
            f"Loaded {total_texts:,} sampled documents"
        )

        logger.info(
            f"Categories: {sorted(set(categories))}"
        )

        metadata = pd.DataFrame({
            "category": categories,
            "clean_text": texts,
            "embedding_index": range(total_texts)
        })

        del df
        gc.collect()

        return texts, metadata

    def generate_embeddings(
        self,
        texts: List[str],
        output_dir: str,
        metadata: pd.DataFrame = None
    ) -> str:
        """Generate embeddings and save them to disk."""

        total_texts = len(texts)

        if total_texts == 0:
            raise ValueError("No documents available for embedding.")

        self.stats["total_docs"] = total_texts
        self.stats["start_time"] = time.time()

        output_dir = os.path.normpath(output_dir)

        os.makedirs(output_dir, exist_ok=True)

        embeddings_path = os.path.join(
            output_dir,
            "ticket_embeddings.npy"
        )

        metadata_path = os.path.join(
            output_dir,
            "ticket_metadata.csv"
        )

        if metadata is not None:
            metadata.to_csv(
                metadata_path,
                index=False
            )

            logger.info(
                f"Metadata saved to {metadata_path}"
            )

        expected_size_gb = (
            total_texts * self.embedding_dim * 4
        ) / (1024 ** 3)

        logger.info(
            f"Expected embedding size: {expected_size_gb:.3f} GB"
        )

        logger.info(
            f"Generating embeddings for {total_texts:,} documents"
        )

        logger.info(
            f"Batch size: {self.batch_size}"
        )

        # Use a temporary memory-mapped file.
        # This avoids keeping the entire embedding matrix in RAM.

        temp_path = os.path.join(
            output_dir,
            "ticket_embeddings_temp.npy"
        )

        embeddings_array = np.lib.format.open_memmap(
            temp_path,
            mode="w+",
            dtype=np.float32,
            shape=(total_texts, self.embedding_dim)
        )

        start_time = time.time()

        try:

            for start in tqdm(
                range(0, total_texts, self.batch_size),
                desc="Generating embeddings",
                unit="batch"
            ):

                end = min(
                    start + self.batch_size,
                    total_texts
                )

                batch_texts = texts[start:end]

                batch_embeddings = self.model.encode(
                    batch_texts,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )

                embeddings_array[start:end] = (
                    batch_embeddings.astype(np.float32)
                )

                del batch_embeddings

                if (
                    self.device == "cuda"
                    and start // self.batch_size % 50 == 0
                ):
                    torch.cuda.empty_cache()

            embeddings_array.flush()

            del embeddings_array

            # Replace the final file only after successful generation.
            if os.path.exists(embeddings_path):
                os.remove(embeddings_path)

            os.replace(
                temp_path,
                embeddings_path
            )

        except Exception:

            logger.exception(
                "Embedding generation failed."
            )

            try:
                del embeddings_array
            except Exception:
                pass

            gc.collect()

            raise

        elapsed_time = time.time() - start_time

        self.stats["end_time"] = time.time()
        self.stats["docs_per_second"] = (
            total_texts / elapsed_time
        )
        self.stats["elapsed_minutes"] = (
            elapsed_time / 60
        )

        logger.info("Embedding generation completed.")

        logger.info(
            f"Time taken: {elapsed_time / 60:.2f} minutes"
        )

        logger.info(
            f"Speed: {self.stats['docs_per_second']:.2f} documents/second"
        )

        self._verify_embeddings(
            embeddings_path,
            total_texts
        )

        self._save_stats(output_dir)

        return embeddings_path

    def _verify_embeddings(
        self,
        embeddings_path: str,
        expected_shape: int
    ):
        """Verify the saved embedding file."""

        logger.info("Verifying embeddings...")

        embeddings = np.load(
            embeddings_path,
            mmap_mode="r",
            allow_pickle=False
        )

        actual_shape = embeddings.shape[0]

        if actual_shape != expected_shape:
            raise ValueError(
                f"Shape mismatch: expected {expected_shape}, "
                f"got {actual_shape}"
            )

        logger.info(
            f"Verification successful. Shape: {embeddings.shape}"
        )

        file_size_gb = (
            os.path.getsize(embeddings_path)
            / (1024 ** 3)
        )

        logger.info(
            f"Embedding file size: {file_size_gb:.3f} GB"
        )

        del embeddings

    def _save_stats(self, output_dir: str):
        """Save embedding generation statistics."""

        stats = {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dim,
            "batch_size": self.batch_size,
            "device": self.device,
            "total_documents": self.stats["total_docs"],
            "time_minutes": self.stats["elapsed_minutes"],
            "docs_per_second": self.stats["docs_per_second"],
            "timestamp": datetime.now().isoformat()
        }

        stats_path = os.path.join(
            output_dir,
            "embedding_stats.json"
        )

        with open(
            stats_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                stats,
                f,
                indent=2
            )

        logger.info(
            f"Statistics saved to {stats_path}"
        )

    def run(
        self,
        input_path: Optional[str] = None,
        output_dir: Optional[str] = None
    ) -> Tuple[str, pd.DataFrame]:
        """Run the complete embedding generation pipeline."""

        base_dir = settings.PROJECT_ROOT

        if input_path is None:
            input_path = os.path.join(
                base_dir,
                settings.DATA_PROCESSED_PATH,
                "merged_support_data.csv"
            )

        if output_dir is None:
            output_dir = os.path.join(
                base_dir,
                settings.DATA_EMBEDDINGS_PATH
            )

        input_path = os.path.normpath(input_path)
        output_dir = os.path.normpath(output_dir)

        self.setup_device()

        self.load_model()

        texts, metadata = self.load_data(input_path)

        embeddings_path = self.generate_embeddings(
            texts,
            output_dir,
            metadata
        )

        return embeddings_path, metadata


def load_embeddings(
    embeddings_path: str,
    metadata_path: str
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Load saved embeddings and metadata."""

    logger.info(
        f"Loading embeddings from {embeddings_path}"
    )

    embeddings = np.load(
        os.path.normpath(embeddings_path),
        allow_pickle=False
    )

    metadata = pd.read_csv(
        os.path.normpath(metadata_path)
    )

    logger.info(
        f"Embeddings shape: {embeddings.shape}"
    )

    logger.info(
        f"Metadata shape: {metadata.shape}"
    )

    return embeddings, metadata


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Generate support ticket embeddings"
    )

    parser.add_argument(
        "--input",
        type=str,
        help="Input CSV file path"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Output directory path"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Embedding batch size"
    )

    parser.add_argument(
        "--samples-per-category",
        type=int,
        default=4000,
        help="Maximum samples per category"
    )

    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU"
    )

    args = parser.parse_args()

    generator = EmbeddingGenerator(
        batch_size=args.batch_size or settings.BATCH_SIZE,
        use_gpu=not args.no_gpu,
        samples_per_category=args.samples_per_category
    )

    embeddings_path, _ = generator.run(
        input_path=args.input,
        output_dir=args.output
    )

    print("\n" + "=" * 60)
    print("Embedding generation complete!")
    print(f"Output: {embeddings_path}")
    print("=" * 60)
