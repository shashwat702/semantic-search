import numpy as np
from embeddings.embedder import get_embedding

class SemanticCache:

    def __init__(self, threshold=0.85):
        self.cache = []
        self.threshold = threshold
        self.hit = 0
        self.miss = 0

    def cosine(self, a, b):
        return np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b))

    def search(self, query):
        q_emb = get_embedding(query)

        for item in self.cache:
            sim = self.cosine(q_emb, item["embedding"])

            if sim > self.threshold:
                self.hit += 1
                return True, item, sim

        self.miss += 1
        return False, None, None

    def add(self, query, result, embedding, cluster):
        self.cache.append({
            "query": query,
            "result": result,
            "embedding": embedding,
            "cluster": cluster
        })

    def stats(self):
        total = self.hit + self.miss
        return {
            "total_entries": len(self.cache),
            "hit_count": self.hit,
            "miss_count": self.miss,
            "hit_rate": self.hit/total if total>0 else 0
        }

    def clear(self):
        self.cache = []
        self.hit = 0
        self.miss = 0