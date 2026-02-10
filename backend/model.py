import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")


def create_embeddings(texts):
    return model.encode(texts, show_progress_bar=True)


def search_products(query, df, embeddings, threshold=0.25, top_k=5):
    query_emb = model.encode([query])
    scores = cosine_similarity(query_emb, embeddings)[0]
    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = []
    for i in top_indices:
        if scores[i] >= threshold and df.iloc[i]['price_numeric']:
            results.append({
                "name": df.iloc[i].get("product_name", df.iloc[i].get("title")),
                "price": df.iloc[i]["price_numeric"],
                "source": df.iloc[i].get("source"),
                "url": df.iloc[i].get("product_url", df.iloc[i].get("productURL")),
                "similarity": float(scores[i])
            })
    return results
