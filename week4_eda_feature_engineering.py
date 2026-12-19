"""
Week 4 – Exploratory Data Analysis and Feature Engineering
Project: Product Mismatch in Online Skincare
Dataset: Sephora product_info.csv + reviews_*.csv files

HOW TO RUN
1. Install dependencies:
   pip install pandas numpy matplotlib seaborn scipy scikit-learn

2. Put the Sephora CSV files in one folder, for example:
   data/
       product_info.csv
       reviews_0-250.csv
       reviews_250-500.csv
       reviews_500-750.csv
       reviews_750-1250.csv
       reviews_1250-end.csv

3. Run:
   python week4_eda_feature_engineering.py --data_dir data --output_dir week4_outputs

The script saves EDA summary CSVs, engineered feature CSVs and PNG charts.
It does not claim causal or medical effects. Ingredient keyword flags are exploratory only.
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, kruskal

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")


def read_data(data_dir: Path):
    product_path = data_dir / "product_info.csv"
    if not product_path.exists():
        raise FileNotFoundError(f"Missing {product_path}")

    products = pd.read_csv(product_path, low_memory=False)
    review_paths = sorted(data_dir.glob("reviews*.csv"))
    if not review_paths:
        raise FileNotFoundError(
            f"No review CSV files found in {data_dir}. Expected files named reviews*.csv"
        )

    review_parts = []
    for path in review_paths:
        frame = pd.read_csv(path, low_memory=False)
        frame["source_file"] = path.name
        review_parts.append(frame)

    reviews = pd.concat(review_parts, ignore_index=True)
    return products, reviews


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def numeric_if_present(df: pd.DataFrame, columns):
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def safe_ratio(numerator, denominator):
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def profile_data(products, reviews, output_dir):
    rows = []
    for dataset_name, frame in [("products", products), ("reviews", reviews)]:
        for col in frame.columns:
            rows.append({
                "dataset": dataset_name,
                "column": col,
                "dtype": str(frame[col].dtype),
                "missing_count": int(frame[col].isna().sum()),
                "missing_pct": round(float(frame[col].isna().mean() * 100), 2),
                "unique_non_null": int(frame[col].nunique(dropna=True)),
            })
    pd.DataFrame(rows).to_csv(output_dir / "eda_profile.csv", index=False)

    quality = {
        "product_rows": int(len(products)),
        "review_rows": int(len(reviews)),
        "product_duplicate_ids": int(
            products["product_id"].duplicated().sum()
        ) if "product_id" in products else None,
        "duplicate_review_rows": int(reviews.duplicated().sum()),
        "review_files_loaded": int(reviews["source_file"].nunique())
            if "source_file" in reviews else None,
    }
    pd.Series(quality, name="value").to_csv(output_dir / "qa_summary.csv")


def prepare_data(products, reviews):
    products = normalize_columns(products)
    reviews = normalize_columns(reviews)

    product_numeric = [
        "price_usd", "value_price_usd", "sale_price_usd",
        "rating", "loves_count", "reviews"
    ]
    review_numeric = [
        "rating", "helpfulness", "total_feedback_count",
        "total_neg_feedback_count", "total_pos_feedback_count", "price_usd"
    ]
    products = numeric_if_present(products, product_numeric)
    reviews = numeric_if_present(reviews, review_numeric)

    for frame in [products, reviews]:
        if "product_id" in frame:
            frame["product_id"] = frame["product_id"].astype("string").str.strip()

    if "submission_time" in reviews:
        reviews["submission_time"] = pd.to_datetime(
            reviews["submission_time"], errors="coerce", utc=True
        )

    # Keep raw fields; invalid values are flagged rather than silently discarded.
    if "price_usd" in products:
        products["invalid_price_flag"] = (
            products["price_usd"].lt(0).fillna(False).astype("int8")
        )
        products.loc[products["price_usd"] < 0, "price_usd"] = np.nan

    if "rating" in reviews:
        reviews["invalid_rating_flag"] = (
            ~reviews["rating"].between(1, 5) & reviews["rating"].notna()
        ).astype("int8")
        reviews.loc[~reviews["rating"].between(1, 5), "rating"] = np.nan

    return products, reviews


def make_product_features(products):
    p = products.copy()

    if "price_usd" in p:
        p["price_log"] = np.log1p(p["price_usd"].clip(lower=0))
        q1, q3 = p["price_usd"].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        p["price_outlier_flag"] = (
            (p["price_usd"] < low) | (p["price_usd"] > high)
        ).fillna(False).astype("int8")

        # Quantile-based bands; duplicates='drop' handles repeated cut points.
        try:
            p["price_band"] = pd.qcut(
                p["price_usd"], q=3,
                labels=["budget", "mid", "premium"],
                duplicates="drop"
            ).astype("string")
        except ValueError:
            p["price_band"] = "unassigned"

    if "loves_count" in p:
        p["popularity_log"] = np.log1p(p["loves_count"].clip(lower=0))

    if "reviews" in p:
        p["review_volume_log"] = np.log1p(p["reviews"].clip(lower=0))

    if {"value_price_usd", "sale_price_usd"}.issubset(p.columns):
        p["discount_pct"] = (
            (p["value_price_usd"] - p["sale_price_usd"])
            / p["value_price_usd"].replace(0, np.nan)
        ) * 100

    if "ingredients" in p:
        p["ingredient_text_missing"] = p["ingredients"].isna().astype("int8")

        def tokens(value):
            if pd.isna(value):
                return []
            # Basic exploratory parser only; not a validated INCI parser.
            return [
                x.strip().lower()
                for x in re.split(r"[,;]", str(value))
                if x.strip()
            ]

        p["ingredient_tokens"] = p["ingredients"].apply(tokens)
        p["ingredient_count"] = p["ingredient_tokens"].str.len()

        ingredient_groups = {
            "mentions_hyaluronic_acid": ["hyaluronic acid", "sodium hyaluronate"],
            "mentions_niacinamide": ["niacinamide"],
            "mentions_retinol": ["retinol", "retinal"],
            "mentions_salicylic_acid": ["salicylic acid"],
            "mentions_glycerin": ["glycerin", "glycerol"],
            "mentions_fragrance": ["fragrance", "parfum"],
        }
        raw = p["ingredients"].fillna("").str.lower()
        for feature, terms in ingredient_groups.items():
            pattern = "|".join(re.escape(term) for term in terms)
            p[feature] = raw.str.contains(pattern, regex=True).astype("int8")

    return p


def make_review_features(reviews):
    r = reviews.copy()

    if "review_text" in r:
        r["review_text"] = r["review_text"].fillna("").astype(str)
        r["review_word_count"] = r["review_text"].str.split().str.len()
        r["review_char_count"] = r["review_text"].str.len()
        text = r["review_text"].str.lower()

        aspects = {
            "hydration": ["hydrating", "moisturizing", "dry", "dehydrated"],
            "irritation": ["irritation", "stinging", "burning", "redness"],
            "breakouts": ["breakout", "acne", "pimple", "clogged pores"],
            "fragrance": ["scent", "fragrance", "smell", "perfume"],
            "texture": ["greasy", "sticky", "lightweight", "texture"],
            "value": ["price", "expensive", "worth", "value"],
        }
        for aspect, terms in aspects.items():
            pattern = "|".join(re.escape(term) for term in terms)
            r[f"mentions_{aspect}"] = text.str.contains(
                pattern, regex=True
            ).astype("int8")

    if "submission_time" in r:
        r["review_month"] = r["submission_time"].dt.to_period("M").astype("string")
        # Fixed analysis cut-off: latest valid date in the loaded dataset.
        cutoff = r["submission_time"].max()
        r["review_recency_days"] = (
            cutoff - r["submission_time"]
        ).dt.total_seconds() / 86400

    if {"total_pos_feedback_count", "total_feedback_count"}.issubset(r.columns):
        r["positive_feedback_ratio"] = safe_ratio(
            r["total_pos_feedback_count"], r["total_feedback_count"]
        )

    if {"total_neg_feedback_count", "total_feedback_count"}.issubset(r.columns):
        r["negative_feedback_ratio"] = safe_ratio(
            r["total_neg_feedback_count"], r["total_feedback_count"]
        )

    if "skin_type" in r:
        r["skin_type_clean"] = (
            r["skin_type"].astype("string").str.strip().str.lower()
            .replace({"": pd.NA, "nan": pd.NA})
        )
    return r


def save_visualizations(products, reviews, output_dir):
    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)

    if "price_usd" in products:
        data = products["price_usd"].dropna()
        if len(data):
            plt.figure(figsize=(9, 5))
            sns.histplot(data, bins=40, kde=True)
            plt.xscale("log")
            plt.title("Product price distribution (log scale)")
            plt.xlabel("Price (USD)")
            plt.tight_layout()
            plt.savefig(figures / "product_price_distribution.png", dpi=160)
            plt.close()

    if {"rating", "primary_category"}.issubset(products.columns):
        tmp = products[["rating", "primary_category"]].dropna()
        counts = tmp["primary_category"].value_counts()
        keep = counts[counts >= 10].index
        tmp = tmp[tmp["primary_category"].isin(keep)]
        if len(tmp):
            plt.figure(figsize=(12, 6))
            sns.boxplot(data=tmp, x="primary_category", y="rating")
            plt.xticks(rotation=45, ha="right")
            plt.title("Product rating by primary category")
            plt.tight_layout()
            plt.savefig(figures / "rating_by_category.png", dpi=160)
            plt.close()

    if {"rating", "skin_type"}.issubset(reviews.columns):
        tmp = reviews[["rating", "skin_type"]].dropna()
        counts = tmp["skin_type"].value_counts()
        keep = counts[counts >= 20].index
        tmp = tmp[tmp["skin_type"].isin(keep)]
        if len(tmp):
            plt.figure(figsize=(10, 5))
            sns.boxplot(data=tmp, x="skin_type", y="rating")
            plt.xticks(rotation=30, ha="right")
            plt.title("Review rating by self-reported skin type")
            plt.tight_layout()
            plt.savefig(figures / "review_rating_by_skin_type.png", dpi=160)
            plt.close()

    if "submission_time" in reviews:
        monthly = (
            reviews.dropna(subset=["submission_time"])
            .assign(month=lambda x: x["submission_time"].dt.to_period("M").astype(str))
            .groupby("month").size().rename("review_count").reset_index()
        )
        if len(monthly):
            monthly.to_csv(output_dir / "monthly_review_trends.csv", index=False)
            plt.figure(figsize=(11, 5))
            sns.lineplot(data=monthly, x="month", y="review_count", marker="o")
            plt.xticks(rotation=45, ha="right")
            plt.title("Monthly review volume")
            plt.tight_layout()
            plt.savefig(figures / "monthly_review_volume.png", dpi=160)
            plt.close()


def create_summaries(products, reviews, output_dir):
    if "primary_category" in products:
        cols = [c for c in [
            "price_usd", "rating", "loves_count", "reviews"
        ] if c in products.columns]
        if cols:
            summary = products.groupby("primary_category", dropna=False)[cols].agg(
                ["count", "mean", "median"]
            )
            summary.to_csv(output_dir / "category_product_summary.csv")

    if "skin_type" in reviews and "rating" in reviews:
        agg = reviews.groupby("skin_type", dropna=False).agg(
            review_count=("rating", "size"),
            mean_rating=("rating", "mean"),
            median_rating=("rating", "median"),
        )
        if "is_recommended" in reviews:
            agg["recommendation_rate"] = reviews.groupby(
                "skin_type", dropna=False
            )["is_recommended"].mean()
        agg.to_csv(output_dir / "review_skin_type_summary.csv")

    if "product_id" in products and "product_id" in reviews:
        product_ids = set(products["product_id"].dropna())
        reviews["product_match_flag"] = reviews["product_id"].isin(product_ids)
        match_rate = reviews["product_match_flag"].mean()
        pd.DataFrame([{
            "review_rows": len(reviews),
            "matched_review_rows": int(reviews["product_match_flag"].sum()),
            "match_rate": float(match_rate)
        }]).to_csv(output_dir / "product_review_join_coverage.csv", index=False)

    # Correlation summary, only where enough numeric data exists.
    numeric = products.select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        numeric.corr(method="spearman").to_csv(
            output_dir / "product_spearman_correlations.csv"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder containing product and review CSV files")
    parser.add_argument("--output_dir", default="week4_outputs")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Sephora product and review files...")
    products, reviews = read_data(data_dir)
    products, reviews = prepare_data(products, reviews)

    print("Creating engineered features...")
    product_features = make_product_features(products)
    review_features = make_review_features(reviews)

    print("Generating EDA tables and charts...")
    profile_data(products, reviews, output_dir)
    create_summaries(product_features, review_features, output_dir)
    save_visualizations(product_features, review_features, output_dir)

    # CSV outputs are suitable for inspection; list-like ingredient tokens
    # are converted to strings by pandas during CSV export.
    product_features.to_csv(output_dir / "product_features.csv", index=False)
    review_features.to_csv(output_dir / "review_features.csv", index=False)

    feature_dictionary = pd.DataFrame([
        ["price_log", "log1p(price_usd)", "Product", "Reduces price skew"],
        ["price_band", "Tertile bands of price_usd", "Product", "Budget/mid/premium segmentation"],
        ["popularity_log", "log1p(loves_count)", "Product", "Popularity with reduced skew"],
        ["ingredient_count", "Count of comma/semicolon-separated tokens", "Product", "Basic ingredient-list size proxy"],
        ["mentions_irritation", "Keyword match in review_text", "Review", "Exploratory aspect flag; requires validation"],
        ["review_word_count", "Word count of review_text", "Review", "Review length/completeness"],
        ["review_recency_days", "Latest review date minus submission_time", "Review", "Temporal weighting"],
        ["positive_feedback_ratio", "Positive feedback / total feedback", "Review", "Relative helpful feedback signal"],
    ], columns=["feature", "definition", "level", "purpose"])
    feature_dictionary.to_csv(output_dir / "feature_dictionary.csv", index=False)

    print(f"Done. Outputs saved in: {output_dir.resolve()}")
    print("Review aspect flags are keyword baselines, not validated sentiment predictions.")


if __name__ == "__main__":
    main()
