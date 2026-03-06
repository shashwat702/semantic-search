from sklearn.mixture import GaussianMixture

class FuzzyCluster:

    def __init__(self, n_clusters=10):
        self.model = GaussianMixture(n_components=n_clusters)

    def fit(self, embeddings):
        self.model.fit(embeddings)

    def predict(self, embedding):
        return self.model.predict_proba([embedding])[0]

    def dominant_cluster(self, embedding):
        probs = self.predict(embedding)
        return probs.argmax()