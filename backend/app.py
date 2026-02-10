from flask import Flask, request, jsonify
from data_loader import load_flipkart_data, load_amazon_data
from model import create_embeddings, search_products
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

flipkart_df = load_flipkart_data(
    os.path.join(BASE_DIR, "cleaned_flipkart_data.csv")
)
amazon_df = load_amazon_data(
    os.path.join(BASE_DIR, "amazon_products.csv")
)

flipkart_df["source"] = "Flipkart"
amazon_df["source"] = "Amazon"

flipkart_embeddings = create_embeddings(
    flipkart_df["search_text"].astype(str).tolist()
)
amazon_embeddings = create_embeddings(
    amazon_df["search_text"].astype(str).tolist()
)


@app.route("/chat", methods=["POST"])
def chat():
    user_query = request.json["query"]

    flipkart_results = search_products(
        user_query, flipkart_df, flipkart_embeddings
    )
    amazon_results = search_products(
        user_query, amazon_df, amazon_embeddings
    )

    all_results = flipkart_results + amazon_results
    all_results.sort(key=lambda x: x["price"])

    if not all_results:
        return jsonify({"message": "No product found"})

    return jsonify({
        "cheapest": all_results[0],
        "all_results": all_results[:5]
    })


if __name__ == "__main__":
    app.run(port=5000, debug=True)
