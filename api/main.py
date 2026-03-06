from fastapi import FastAPI
from pydantic import BaseModel

from embeddings.embedder import get_embedding, embed_documents
from cache.semantic_cache import SemanticCache
from clustering.fuzzy_cluster import FuzzyCluster
from data.load_dataset import load_data
from vector_db.vectordb import VectorDB


app = FastAPI()



cache = SemanticCache()
cluster = FuzzyCluster()


documents = load_data()


doc_embeddings = embed_documents(documents[:2000])


cluster.fit(doc_embeddings)


vectordb = VectorDB(dim=384)


vectordb.add(doc_embeddings, documents[:2000])



class Query(BaseModel):
    query: str




@app.post("/query")
def query_api(q: Query):

    hit, item, sim = cache.search(q.query)

    if hit:
        return {
            "query": q.query,
            "cache_hit": True,
            "matched_query": item["query"],
            "similarity_score": float(sim),
            "result": item["result"],
            "dominant_cluster": int(item["cluster"])
        }

    embedding = get_embedding(q.query)

    results = vectordb.search(embedding, k=3)
    result = results[0]

    cluster_id = int(cluster.dominant_cluster(embedding))

    cache.add(q.query, result, embedding, cluster_id)

    return {
        "query": q.query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": cluster_id
    }




@app.get("/cache/stats")
def stats():
    return cache.stats()




@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "cache cleared"}