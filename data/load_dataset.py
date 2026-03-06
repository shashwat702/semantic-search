from sklearn.datasets import fetch_20newsgroups

def load_data():
    dataset = fetch_20newsgroups(subset='all')
    documents = dataset.data
    return documents

docs = load_data()
print(len(docs))