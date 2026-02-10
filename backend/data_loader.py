import pandas as pd
import re

def extract_price(value):
    if pd.isna(value):
        return None
    value = str(value).replace(',', '').replace('₹', '').replace('$', '')
    match = re.search(r'[\d.]+', value)
    return float(match.group()) if match else None


def load_flipkart_data(path):
    df = pd.read_csv(path)

    # FORCE search_text creation
    df["search_text"] = (
        df.get("product_name", "").astype(str) + " " +
        df.get("brand", "").astype(str) + " " +
        df.get("description", "").astype(str)
    ).str.strip().str[:500]

    df["price_numeric"] = df.get("retail_price").apply(extract_price)

    return df


def load_amazon_data(path):
    df = pd.read_csv(path)

    # FORCE search_text creation
    df["search_text"] = df.get("title", "").astype(str).str[:500]
    df["price_numeric"] = df.get("price").apply(extract_price)

    return df
