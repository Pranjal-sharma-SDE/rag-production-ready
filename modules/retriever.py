import faiss
import numpy as np
import os
import pickle

class FaissRetriever:
    def __init__(self, dim: int, index_path: str):
        self.index_path = index_path
        self.index = faiss.IndexFlatIP(dim)
        self.texts = []

        if os.path.exists(index_path):
            self._load()

    def add(self, embeddings, texts):
        self.index.add(embeddings)
        self.texts.extend(texts)
        self._save()

    def search(self, query_embedding, top_k=5):
        scores, indices = self.index.search(
            query_embedding.reshape(1, -1), top_k
        )
        return [self.texts[i] for i in indices[0]]

    def _save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.index_path + ".pkl", "wb") as f:
            pickle.dump(self.texts, f)

    def _load(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.index_path + ".pkl", "rb") as f:
            self.texts = pickle.load(f)
