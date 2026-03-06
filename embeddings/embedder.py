from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embedding(text):
    return model.encode(text)

def embed_documents(docs):
    return model.encode(docs)
print(get_embedding("hello world").shape)