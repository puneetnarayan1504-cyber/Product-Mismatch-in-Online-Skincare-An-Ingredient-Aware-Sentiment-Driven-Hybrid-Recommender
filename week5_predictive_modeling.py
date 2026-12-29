#!/usr/bin/env python3
"""
Week 5 - Predictive Modeling and Algorithm Selection
Project: Ingredient-Aware, Sentiment-Driven Hybrid Skincare Recommender

This script:
1. Loads the Week 4 product_features.csv file.
2. Builds a TF-IDF content-based product recommender.
3. Builds a simple popularity/rating baseline.
4. Saves example recommendations and a model-readiness summary.

Important:
- This is a practical baseline implementation, not a trained sentiment model.
- It does not claim that ingredients are safe/effective or suitable for a person.
- Ingredient exclusions supplied by a user are treated as hard filters.
- Collaborative filtering is not fabricated from product-level aggregates; it needs
  review-level user-product interactions (user ID + product ID).
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


TEXT_COLUMNS = [
    "product_name",
    "brand_name",
    "ingredients",
    "highlights",
    "primary_category",
    "secondary_category",
    "tertiary_category",
]


def parse_listish(value) -> str:
    """Convert list-like CSV cells into readable text without failing on NaN."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return " ".join(str(x) for x in parsed)
    except (ValueError, SyntaxError):
        pass
    return text


def clean_text(value) -> str:
    text = parse_listish(value).lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_products(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Product file not found: {path}\n"
            "Place product_features.csv in the data folder or pass --products."
        )

    df = pd.read_csv(path, low_memory=False)
    required = {"product_id", "product_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in product file: {sorted(missing)}")

    df = df.drop_duplicates(subset=["product_id"]).copy()
    for col in TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    # Restrict this internship recommender to skincare categories when available.
    if "primary_category" in df.columns:
        category_text = df["primary_category"].fillna("").astype(str).str.lower()
        skincare_mask = category_text.str.contains(
            r"skin|moistur|cleanser|serum|sunscreen|face|treatment|toner|mask",
            regex=True,
        )
        if skincare_mask.any():
            df = df.loc[skincare_mask].copy()

    df = df.reset_index(drop=True)
    df["content_text"] = ""
    for col in TEXT_COLUMNS:
        df["content_text"] += " " + df[col].map(clean_text)

    # Keep only useful text rows; TF-IDF can handle empty strings but they add no value.
    df["content_text"] = df["content_text"].str.strip()
    return df


def popularity_score(df: pd.DataFrame) -> pd.Series:
    """A transparent baseline using rating and log review/love counts."""
    rating = pd.to_numeric(df.get("rating", 0), errors="coerce")
    reviews = pd.to_numeric(df.get("reviews", 0), errors="coerce")
    loves = pd.to_numeric(df.get("loves_count", 0), errors="coerce")

    rating = rating.fillna(rating.median() if rating.notna().any() else 0)
    reviews = reviews.fillna(0).clip(lower=0)
    loves = loves.fillna(0).clip(lower=0)

    # Weighted rating plus modest popularity terms; scores are for ranking, not prediction.
    return (
        0.70 * (rating / 5.0)
        + 0.20 * (np.log1p(reviews) / max(np.log1p(reviews).max(), 1))
        + 0.10 * (np.log1p(loves) / max(np.log1p(loves).max(), 1))
    )


def build_content_model(df: pd.DataFrame):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_features=50000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(df["content_text"].fillna(""))
    return vectorizer, matrix


def recommend_similar(
    df: pd.DataFrame,
    matrix,
    product_id: str,
    top_n: int = 10,
    excluded_ingredients: list[str] | None = None,
) -> pd.DataFrame:
    matches = df.index[df["product_id"].astype(str) == str(product_id)].tolist()
    if not matches:
        raise ValueError(f"Product ID '{product_id}' was not found.")
    idx = matches[0]

    similarities = cosine_similarity(matrix[idx], matrix).ravel()
    result = df.copy()
    result["content_similarity"] = similarities
    result = result[result.index != idx]

    # User-specified exclusions are hard filters; do not infer personal suitability.
    exclusions = [x.strip().lower() for x in (excluded_ingredients or []) if x.strip()]
    if exclusions:
        ingredient_text = result["ingredients"].map(clean_text)
        keep = ~ingredient_text.apply(
            lambda text: any(term in text for term in exclusions)
        )
        result = result.loc[keep]

    result["popularity_score"] = popularity_score(result)
    result = result.sort_values(
        ["content_similarity", "popularity_score"], ascending=False
    )
    return result.head(top_n)


def main():
    parser = argparse.ArgumentParser(description="Run Week 5 skincare recommender baselines.")
    parser.add_argument("--products", default="data/product_features.csv",
                        help="Path to Week 4 product_features.csv")
    parser.add_argument("--output_dir", default="week5_outputs",
                        help="Folder for generated CSV outputs")
    parser.add_argument("--product_id", default=None,
                        help="Product ID to find similar products; defaults to first skincare item")
    parser.add_argument("--top_n", type=int, default=10)
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="Optional ingredient terms to exclude, e.g. --exclude fragrance alcohol")
    args = parser.parse_args()

    products_path = Path(args.products)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        products = load_products(products_path)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if products.empty:
        print("No product rows available after filtering.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(products):,} unique product records.")
    print("Building TF-IDF content model...")
    vectorizer, tfidf_matrix = build_content_model(products)
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

    # Save the top products from the simple baseline.
    baseline = products.copy()
    baseline["popularity_score"] = popularity_score(baseline)
    baseline = baseline.sort_values("popularity_score", ascending=False)
    baseline_cols = [
        c for c in [
            "product_id", "product_name", "brand_name", "primary_category",
            "rating", "reviews", "loves_count", "price_usd", "popularity_score"
        ] if c in baseline.columns
    ]
    baseline[baseline_cols].head(100).to_csv(
        output_dir / "popularity_baseline_top100.csv", index=False
    )

    chosen_id = args.product_id or str(products.iloc[0]["product_id"])
    recommendations = recommend_similar(
        products,
        tfidf_matrix,
        chosen_id,
        top_n=max(1, args.top_n),
        excluded_ingredients=args.exclude,
    )

    rec_cols = [
        c for c in [
            "product_id", "product_name", "brand_name", "primary_category",
            "rating", "reviews", "price_usd", "content_similarity",
            "popularity_score", "ingredients"
        ] if c in recommendations.columns
    ]
    recommendations[rec_cols].to_csv(
        output_dir / "content_based_recommendations.csv", index=False
    )

    # Document what this script can and cannot evaluate with product-level data.
    summary = pd.DataFrame([
        {"item": "unique_products_used", "value": len(products)},
        {"item": "tfidf_features", "value": tfidf_matrix.shape[1]},
        {"item": "content_model", "value": "TF-IDF + cosine similarity"},
        {"item": "baseline", "value": "rating + review volume + loves count"},
        {"item": "sentiment_model_trained", "value": "No - review text labels/model not supplied"},
        {"item": "collaborative_filtering_evaluated", "value": "No - requires user_id/product_id interactions"},
        {"item": "offline_precision_recall_evaluated", "value": "No - requires held-out user-item interactions"},
    ])
    summary.to_csv(output_dir / "week5_model_readiness_summary.csv", index=False)

    print("\nTop recommendations:")
    display_cols = [c for c in ["product_id", "product_name", "brand_name", "content_similarity"] if c in recommendations.columns]
    print(recommendations[display_cols].head(10).to_string(index=False))
    print(f"\nDone. Results saved in: {output_dir.resolve()}")
    print("Note: these are baseline recommendations, not evidence of clinical suitability or ingredient efficacy.")


if __name__ == "__main__":
    main()
