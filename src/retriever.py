"""
RAG Retriever: Embeds emails using sentence-transformers, indexes with FAISS,
and retrieves the top-K most similar past emails for few-shot prompting.

Key design decisions:
- No chunking: each email is short (50-500 words), so each entry is one atomic unit.
- We embed only the incoming email (subject + body), not the reply.
- FAISS IndexFlatIP with normalized vectors = cosine similarity.
- Index is cached to disk and invalidated via dataset hash.
"""

import hashlib
import json
import os

import faiss
import numpy as np
from rich.console import Console
from fastembed import TextEmbedding

from src.config import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    FAISS_CACHE_DIR,
    RAG_TOP_K,
)

console = Console()


class EmailRetriever:
    """Semantic search over past emails using sentence-transformers + FAISS."""

    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path
        self.dataset: list[dict] = self._load_dataset()

        console.print("[dim]Loading embedding model...[/]", end=" ")
        self.model = TextEmbedding(EMBEDDING_MODEL)
        console.print("[dim]Done.[/]")

        self.index: faiss.IndexFlatIP | None = None
        self._init_index()

    def _load_dataset(self) -> list[dict]:
        """Load dataset.json and return the list of entries."""
        if not os.path.exists(self.dataset_path):
            console.print(
                f"[yellow]Warning: Dataset not found at {self.dataset_path}. "
                "Starting with empty dataset.[/]"
            )
            return []

        with open(self.dataset_path, "r") as f:
            data = json.load(f)

        return data

    def _compute_dataset_hash(self) -> str:
        """Compute SHA256 hash of the dataset file for cache invalidation."""
        if not os.path.exists(self.dataset_path):
            return "empty"

        with open(self.dataset_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]

    def _get_embedding_text(self, entry: dict) -> str:
        """
        Build the text to embed for a dataset entry.
        We embed subject + body of the INCOMING email only.
        The reply is what we retrieve, not what we search by.
        """
        email = entry["incoming_email"]
        return f"{email.get('subject', '')} {email.get('body', '')}"

    def _init_index(self):
        """Load cached FAISS index or build a fresh one."""
        if len(self.dataset) == 0:
            console.print("[dim]Empty dataset — skipping index build.[/]")
            return

        if self._cache_is_valid():
            console.print("[dim]Loading cached FAISS index...[/]", end=" ")
            index_path = os.path.join(FAISS_CACHE_DIR, "index.faiss")
            self.index = faiss.read_index(index_path)
            console.print("[dim]Done.[/]")
        else:
            self._build_index()

    def _cache_is_valid(self) -> bool:
        """Check if cached index matches current dataset."""
        meta_path = os.path.join(FAISS_CACHE_DIR, "index_meta.json")
        index_path = os.path.join(FAISS_CACHE_DIR, "index.faiss")

        if not os.path.exists(meta_path) or not os.path.exists(index_path):
            return False

        with open(meta_path, "r") as f:
            meta = json.load(f)

        current_hash = self._compute_dataset_hash()
        return (
            meta.get("dataset_hash") == current_hash
            and meta.get("model") == EMBEDDING_MODEL
            and meta.get("num_entries") == len(self.dataset)
        )

    def _build_index(self):
        """Embed all incoming emails, build FAISS index, and save to cache."""
        console.print(
            f"[dim]Building FAISS index for {len(self.dataset)} emails...[/]",
            end=" ",
        )

        # Prepare texts to embed
        texts = [self._get_embedding_text(entry) for entry in self.dataset]

        # Encode (fastembed returns an iterator of numpy arrays)
        embeddings_list = list(self.model.embed(texts))
        embeddings = np.array(embeddings_list).astype(np.float32)
        faiss.normalize_L2(embeddings)  # ensure normalized for inner product

        # Build FAISS index (brute-force inner product)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        # Save to cache
        self._save_cache()
        console.print("[dim]Done.[/]")

    def _save_cache(self):
        """Persist FAISS index and metadata to disk."""
        os.makedirs(FAISS_CACHE_DIR, exist_ok=True)

        index_path = os.path.join(FAISS_CACHE_DIR, "index.faiss")
        meta_path = os.path.join(FAISS_CACHE_DIR, "index_meta.json")

        faiss.write_index(self.index, index_path)

        meta = {
            "dataset_hash": self._compute_dataset_hash(),
            "model": EMBEDDING_MODEL,
            "num_entries": len(self.dataset),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    def retrieve(
        self, email_subject: str, email_body: str, top_k: int = RAG_TOP_K
    ) -> list[dict]:
        """
        Find the top-k most similar past emails with their replies.

        Args:
            email_subject: Subject line of the incoming email.
            email_body: Body text of the incoming email.
            top_k: Number of results to return.

        Returns:
            List of dataset entries, each augmented with a 'similarity' score.
        """
        if self.index is None or len(self.dataset) == 0:
            return []

        # Clamp top_k to dataset size
        top_k = min(top_k, len(self.dataset))

        # Embed the query
        query_text = f"{email_subject} {email_body}"
        query_vec_list = list(self.model.embed([query_text]))
        query_vec = np.array(query_vec_list).astype(np.float32)
        faiss.normalize_L2(query_vec)

        # Search FAISS
        scores, indices = self.index.search(query_vec, top_k)

        # Build results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  # FAISS returns -1 for unfilled slots
                continue
            entry = self.dataset[int(idx)].copy()
            entry["similarity"] = round(float(score), 4)
            results.append(entry)

        return results

    def add_example(self, entry: dict):
        """
        Add a new example to the dataset and rebuild the FAISS index.
        At our scale (~100-500 entries), a full rebuild is instant (<100ms).
        """
        self.dataset.append(entry)
        self._save_dataset()
        self._build_index()

    def _save_dataset(self):
        """Write the current dataset back to disk."""
        os.makedirs(os.path.dirname(self.dataset_path), exist_ok=True)
        with open(self.dataset_path, "w") as f:
            json.dump(self.dataset, f, indent=2)

    def get_dataset_size(self) -> int:
        """Return the number of entries in the dataset."""
        return len(self.dataset)
