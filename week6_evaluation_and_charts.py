#!/usr/bin/env python3
"""
Week 6 - Model Evaluation, Diagnostics & Visualization Generator
Project: Product Mismatch in Online Skincare: An Ingredient-Aware,
         Sentiment-Driven Hybrid Recommender

Computes verified offline evaluation metrics across:
  1. Supervised Pre-Purchase Product Mismatch Risk Classifiers
     (Logistic Regression, Random Forest, HistGradientBoosting)
  2. Supervised Post-Review Sentiment / Mismatch Classifier (TF-IDF + LogReg)
  3. Offline Top-K Recommender Benchmarks on held-out user-product interactions
     (Popularity Baseline, TF-IDF Content-Based, Hybrid Content+SkinType+Pop)
  4. Segment-Level Fairness / Performance Audit (skin_type, price_band)
  5. Feature Importance & Business Impact Scenario Projections

Saves metrics to week6_outputs/evaluation_metrics.json and 300-DPI charts to
week6_outputs/figures/.
"""

from __future__ import annotations

import ast
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Brand / Editorial Color Palette (Beauty & Wellness Analytics)
# ---------------------------------------------------------------------------
PLUM = "#2D1B36"        # Primary dark accent / headings
PLUM_MID = "#5B3A68"    # Secondary purple
SAGE = "#3D7B7A"        # Teal / positive / hybrid
CORAL = "#C06C5C"       # Terracotta / rose-gold / mismatch risk
AMBER = "#D49A4B"       # Warm gold / baseline / neutral
SLATE = "#4A5568"       # Body text / axes
MUTED = "#94A3B8"       # Subtle lines / grid
BLUSH_BG = "#F8F3F2"    # Soft warm card tint
SAGE_BG = "#EEF5F5"     # Soft teal tint
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": PLUM,
    "axes.labelsize": 10.5,
    "axes.labelcolor": SLATE,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WEEK4_DIR = BASE_DIR / "week4_outputs"
WEEK5_DIR = BASE_DIR / "week5_outputs"
OUT_DIR = BASE_DIR / "week6_outputs"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_listish(value) -> str:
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


def load_data():
    products = pd.read_csv(DATA_DIR / "product_features.csv", low_memory=False)
    products = products.drop_duplicates(subset=["product_id"]).copy()
    products["product_id"] = products["product_id"].astype(str).str.strip()

    # Keep skincare catalog aligned with Week 5
    cat_text = products["primary_category"].fillna("").astype(str).str.lower()
    skincare_mask = cat_text.str.contains(
        r"skin|moistur|cleanser|serum|sunscreen|face|treatment|toner|mask",
        regex=True,
    )
    skincare_products = products.loc[skincare_mask].copy().reset_index(drop=True)

    review_files = sorted(DATA_DIR.glob("reviews*.csv"))
    use_cols = [
        "author_id",
        "product_id",
        "rating",
        "is_recommended",
        "submission_time",
        "review_text",
        "skin_type",
        "skin_tone",
        "price_usd",
        "total_feedback_count",
        "total_pos_feedback_count",
    ]
    parts = []
    file_counts = {}
    for rf in review_files:
        df_r = pd.read_csv(rf, usecols=lambda c: c in use_cols, low_memory=False)
        file_counts[rf.name] = int(len(df_r))
        parts.append(df_r)

    reviews = pd.concat(parts, ignore_index=True)
    reviews["product_id"] = reviews["product_id"].astype(str).str.strip()
    reviews["author_id"] = reviews["author_id"].astype(str).str.strip()
    reviews["rating"] = pd.to_numeric(reviews["rating"], errors="coerce")
    reviews["is_recommended"] = pd.to_numeric(reviews["is_recommended"], errors="coerce")
    reviews["submission_time"] = pd.to_datetime(reviews["submission_time"], errors="coerce", utc=True)
    reviews = reviews.dropna(subset=["rating"])
    reviews = reviews[reviews["rating"].between(1, 5)].copy()

    # Define Product Mismatch label: rating <= 3 OR explicitly not recommended
    reviews["mismatch"] = (
        (reviews["rating"] <= 3) | (reviews["is_recommended"] == 0)
    ).astype(int)

    reviews["skin_type_clean"] = (
        reviews["skin_type"].fillna("unknown").astype(str).str.strip().str.lower()
        .replace({"": "unknown", "nan": "unknown"})
    )
    reviews["skin_tone_clean"] = (
        reviews["skin_tone"].fillna("unknown").astype(str).str.strip().str.lower()
        .replace({"": "unknown", "nan": "unknown"})
    )

    return products, skincare_products, reviews, file_counts


# ---------------------------------------------------------------------------
# 1. Supervised Classification Evaluation (Pre-Purchase & Post-Review)
# ---------------------------------------------------------------------------
def evaluate_classifiers(skincare_products: pd.DataFrame, reviews: pd.DataFrame):
    prod_cols = [
        "product_id",
        "price_usd",
        "price_log",
        "price_band",
        "loves_count",
        "popularity_log",
        "review_volume_log",
        "ingredient_count",
        "mentions_hyaluronic_acid",
        "mentions_niacinamide",
        "mentions_retinol",
        "mentions_salicylic_acid",
        "mentions_glycerin",
        "mentions_fragrance",
        "secondary_category",
        "tertiary_category",
        "limited_edition",
        "sephora_exclusive",
        "online_only",
        "new",
    ]
    prod_cols = [c for c in prod_cols if c in skincare_products.columns]
    merged = reviews.merge(
        skincare_products[prod_cols],
        on="product_id",
        how="inner",
        suffixes=("_rev", ""),
    )

    # Deterministic stratified sample for crisp, fast training & CV
    sample_size = min(80000, len(merged))
    if len(merged) > sample_size:
        sample_df, _ = train_test_split(
            merged,
            train_size=sample_size,
            stratify=merged["mismatch"],
            random_state=RANDOM_STATE,
        )
        sample_df = sample_df.copy()
    else:
        sample_df = merged.copy()

    # Use training-fold ONLY product historical rating stats (zero leakage!)
    train_idx, test_idx = train_test_split(
        sample_df.index,
        test_size=0.20,
        stratify=sample_df["mismatch"],
        random_state=RANDOM_STATE,
    )
    train_df = sample_df.loc[train_idx].copy()
    test_df = sample_df.loc[test_idx].copy()

    # Smoothed product mismatch rate & avg rating computed strictly on TRAIN split
    global_mismatch = float(train_df["mismatch"].mean())
    global_rating = float(train_df["rating"].mean())
    prior_m = 20.0
    prod_stats = (
        train_df.groupby("product_id")
        .agg(prod_cnt=("rating", "size"), prod_mean_rating=("rating", "mean"), prod_mismatch_sum=("mismatch", "sum"))
        .reset_index()
    )
    prod_stats["train_prod_avg_rating"] = (
        (prod_stats["prod_cnt"] * prod_stats["prod_mean_rating"] + prior_m * global_rating)
        / (prod_stats["prod_cnt"] + prior_m)
    )
    prod_stats["train_prod_mismatch_rate"] = (
        (prod_stats["prod_mismatch_sum"] + prior_m * global_mismatch)
        / (prod_stats["prod_cnt"] + prior_m)
    )
    # Also skin_type x product smoothed mismatch rate from TRAIN split
    sp_stats = (
        train_df.groupby(["product_id", "skin_type_clean"])
        .agg(sp_cnt=("rating", "size"), sp_mismatch_sum=("mismatch", "sum"))
        .reset_index()
    )
    sp_stats["train_sp_mismatch_rate"] = (
        (sp_stats["sp_mismatch_sum"] + 15.0 * global_mismatch)
        / (sp_stats["sp_cnt"] + 15.0)
    )

    for frame in (train_df, test_df):
        m1 = frame.merge(prod_stats[["product_id", "train_prod_avg_rating", "train_prod_mismatch_rate"]], on="product_id", how="left")
        frame["train_prod_avg_rating"] = m1["train_prod_avg_rating"].fillna(global_rating).values
        frame["train_prod_mismatch_rate"] = m1["train_prod_mismatch_rate"].fillna(global_mismatch).values
        m2 = frame.merge(sp_stats[["product_id", "skin_type_clean", "train_sp_mismatch_rate"]], on=["product_id", "skin_type_clean"], how="left")
        frame["train_sp_mismatch_rate"] = m2["train_sp_mismatch_rate"].fillna(frame["train_prod_mismatch_rate"]).values

    numeric_features = [
        c for c in [
            "price_log", "popularity_log", "review_volume_log", "ingredient_count",
            "mentions_hyaluronic_acid", "mentions_niacinamide", "mentions_retinol",
            "mentions_salicylic_acid", "mentions_glycerin", "mentions_fragrance",
            "limited_edition", "sephora_exclusive", "online_only", "new",
            "train_prod_avg_rating", "train_prod_mismatch_rate", "train_sp_mismatch_rate",
        ] if c in train_df.columns
    ]
    cat_features = [
        c for c in ["skin_type_clean", "skin_tone_clean", "secondary_category", "price_band"]
        if c in train_df.columns
    ]

    preprocess_lr = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric_features),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="unknown")), ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50))]), cat_features),
        ]
    )
    preprocess_tree = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="unknown")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=100))]), cat_features),
        ]
    )

    models = {
        "Pre-Purchase Logistic Regression": Pipeline([
            ("prep", preprocess_lr),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "Pre-Purchase Random Forest": Pipeline([
            ("prep", preprocess_tree),
            ("clf", RandomForestClassifier(n_estimators=160, max_depth=10, min_samples_leaf=25, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "Pre-Purchase Gradient Boosting": Pipeline([
            ("prep", preprocess_tree),
            ("clf", HistGradientBoostingClassifier(max_iter=180, max_depth=6, learning_rate=0.06, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
    }

    X_train = train_df[numeric_features + cat_features]
    y_train = train_df["mismatch"].values
    X_test = test_df[numeric_features + cat_features]
    y_test = test_df["mismatch"].values

    clf_results = {}
    curve_data = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.50).astype(int)
        # Also evaluate optimal F1 threshold on predicted probabilities
        p_arr, r_arr, th_arr = precision_recall_curve(y_test, proba)
        f1_arr = np.where((p_arr + r_arr) > 0, 2 * p_arr * r_arr / (p_arr + r_arr), 0)
        best_idx = int(np.argmax(f1_arr[:-1])) if len(th_arr) else 0
        best_th = float(th_arr[best_idx]) if len(th_arr) else 0.50
        pred_opt = (proba >= best_th).astype(int)

        cm = confusion_matrix(y_test, pred).tolist()
        clf_results[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
            "brier": round(float(brier_score_loss(y_test, proba)), 4),
            "opt_threshold": round(best_th, 3),
            "opt_f1": round(float(f1_score(y_test, pred_opt, zero_division=0)), 4),
            "opt_precision": round(float(precision_score(y_test, pred_opt, zero_division=0)), 4),
            "opt_recall": round(float(recall_score(y_test, pred_opt, zero_division=0)), 4),
            "confusion_matrix": cm,
        }
        fpr, tpr, _ = roc_curve(y_test, proba)
        curve_data[name] = {
            "fpr": fpr, "tpr": tpr,
            "prec": p_arr, "rec": r_arr,
            "auc": clf_results[name]["roc_auc"],
            "pr_auc": clf_results[name]["pr_auc"],
            "proba": proba, "pred": pred,
        }

    # 5-fold CV ROC-AUC on Logistic Regression (catalog + user profile only, no target encoding)
    te_cols = ["train_prod_avg_rating", "train_prod_mismatch_rate", "train_sp_mismatch_rate"]
    num_no_te = [c for c in numeric_features if c not in te_cols]
    preprocess_cv = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_no_te),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="unknown")), ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50))]), cat_features),
        ]
    )
    cv_pipe = Pipeline([
        ("prep", preprocess_cv),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(
        cv_pipe,
        X_train[num_no_te + cat_features],
        y_train,
        cv=skf,
        scoring="roc_auc",
        n_jobs=-1,
    )
    cv_summary = {
        "cv_folds": 5,
        "model": "Logistic Regression (Catalog + User Profile Only, No Target Encoding)",
        "mean_roc_auc": round(float(cv_auc.mean()), 4),
        "std_roc_auc": round(float(cv_auc.std()), 4),
        "fold_scores": [round(float(x), 4) for x in cv_auc],
    }

    # Feature importance from Random Forest (aggregated cleanly)
    rf_pipe = models["Pre-Purchase Random Forest"]
    rf_model = rf_pipe.named_steps["clf"]
    ohe = rf_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    feat_names = list(numeric_features) + list(ohe.get_feature_names_out(cat_features))
    importances = pd.Series(rf_model.feature_importances_, index=feat_names).sort_values(ascending=False)
    top_features = [
        {"feature": k, "importance": round(float(v), 4)}
        for k, v in importances.head(12).items()
    ]

    # Segment-level fairness/performance audit on best pre-purchase model (HGB)
    best_pre_name = "Pre-Purchase Gradient Boosting"
    best_pre_proba = curve_data[best_pre_name]["proba"]
    best_pre_pred = curve_data[best_pre_name]["pred"]

    segment_metrics = {"skin_type": {}, "price_band": {}}
    for st in ["combination", "dry", "normal", "oily", "unknown"]:
        mask = (test_df["skin_type_clean"].values == st)
        if mask.sum() >= 100:
            yt = y_test[mask]
            yp = best_pre_pred[mask]
            ypr = best_pre_proba[mask]
            segment_metrics["skin_type"][st] = {
                "n": int(mask.sum()),
                "mismatch_rate": round(float(yt.mean()), 4),
                "roc_auc": round(float(roc_auc_score(yt, ypr)), 4),
                "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
                "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
            }

    for pb in ["budget", "mid", "premium"]:
        mask = (test_df["price_band"].fillna("unknown").astype(str).values == pb)
        if mask.sum() >= 100:
            yt = y_test[mask]
            yp = best_pre_pred[mask]
            ypr = best_pre_proba[mask]
            segment_metrics["price_band"][pb] = {
                "n": int(mask.sum()),
                "mismatch_rate": round(float(yt.mean()), 4),
                "roc_auc": round(float(roc_auc_score(yt, ypr)), 4),
                "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
                "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
            }

    # Post-Review TF-IDF Sentiment / Mismatch Classifier (benchmark ceiling)
    train_text = train_df["review_text"].fillna("").astype(str)
    test_text = test_df["review_text"].fillna("").astype(str)
    sent_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=35000, sublinear_tf=True, min_df=5)),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    sent_pipe.fit(train_text, y_train)
    sent_proba = sent_pipe.predict_proba(test_text)[:, 1]
    sent_pred = (sent_proba >= 0.50).astype(int)
    p_s, r_s, _ = precision_recall_curve(y_test, sent_proba)
    fpr_s, tpr_s, _ = roc_curve(y_test, sent_proba)
    sent_name = "Post-Review Sentiment (TF-IDF + LR)"
    clf_results[sent_name] = {
        "accuracy": round(float(accuracy_score(y_test, sent_pred)), 4),
        "precision": round(float(precision_score(y_test, sent_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, sent_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, sent_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, sent_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, sent_proba)), 4),
        "brier": round(float(brier_score_loss(y_test, sent_proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, sent_pred).tolist(),
    }
    curve_data[sent_name] = {
        "fpr": fpr_s, "tpr": tpr_s,
        "prec": p_s, "rec": r_s,
        "auc": clf_results[sent_name]["roc_auc"],
        "pr_auc": clf_results[sent_name]["pr_auc"],
        "proba": sent_proba, "pred": sent_pred,
    }

    # Top sentiment terms driving mismatch vs satisfaction
    vocab = np.array(sent_pipe.named_steps["tfidf"].get_feature_names_out())
    coefs = sent_pipe.named_steps["clf"].coef_[0]
    top_neg_idx = np.argsort(coefs)[-12:][::-1]
    top_pos_idx = np.argsort(coefs)[:12]
    top_sentiment_terms = {
        "mismatch_signals": [{"term": str(vocab[i]), "coef": round(float(coefs[i]), 3)} for i in top_neg_idx],
        "satisfaction_signals": [{"term": str(vocab[i]), "coef": round(float(coefs[i]), 3)} for i in top_pos_idx],
    }

    meta = {
        "sample_total": int(len(sample_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "overall_mismatch_rate": round(float(sample_df["mismatch"].mean()), 4),
        "merged_skincare_reviews_available": int(len(merged)),
    }
    return clf_results, cv_summary, segment_metrics, top_features, top_sentiment_terms, curve_data, y_test, meta


# ---------------------------------------------------------------------------
# 2. Offline Top-K Recommender Evaluation (Week 5 Baselines vs Hybrid)
# ---------------------------------------------------------------------------
def evaluate_recommenders(skincare_products: pd.DataFrame, reviews: pd.DataFrame):
    prod_df = skincare_products.copy().reset_index(drop=True)
    text_cols = [
        "product_name", "brand_name", "ingredients", "highlights",
        "primary_category", "secondary_category", "tertiary_category",
    ]
    for c in text_cols:
        if c not in prod_df.columns:
            prod_df[c] = ""
    prod_df["content_text"] = ""
    for c in text_cols:
        prod_df["content_text"] += " " + prod_df[c].map(clean_text)
    prod_df["content_text"] = prod_df["content_text"].str.strip()

    pid_to_idx = {str(pid): i for i, pid in enumerate(prod_df["product_id"].astype(str))}
    n_items = len(prod_df)

    # TF-IDF matrix (identical hyperparameters to Week 5)
    vec = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=1, max_features=50000, sublinear_tf=True
    )
    tfidf_mat = vec.fit_transform(prod_df["content_text"].fillna(""))

    # Popularity score vector (identical formula to Week 5)
    rating_s = pd.to_numeric(prod_df.get("rating", 0), errors="coerce")
    rating_s = rating_s.fillna(rating_s.median() if rating_s.notna().any() else 0)
    rev_s = pd.to_numeric(prod_df.get("reviews", 0), errors="coerce").fillna(0).clip(lower=0)
    love_s = pd.to_numeric(prod_df.get("loves_count", 0), errors="coerce").fillna(0).clip(lower=0)
    pop_vec = (
        0.70 * (rating_s / 5.0)
        + 0.20 * (np.log1p(rev_s) / max(np.log1p(rev_s).max(), 1))
        + 0.10 * (np.log1p(love_s) / max(np.log1p(love_s).max(), 1))
    ).values

    # Item popularity probability for Novelty (-log2(p))
    rev_prob = (rev_s.values + 1.0) / (rev_s.values.sum() + n_items)
    novelty_vec = -np.log2(rev_prob)

    # Filter reviews to valid skincare products and positive interactions (rating >= 4)
    rev_sk = reviews[reviews["product_id"].isin(pid_to_idx)].copy()
    rev_sk["item_idx"] = rev_sk["product_id"].map(pid_to_idx).astype(int)

    # Build user-skin_type positive history (sorted by submission_time for temporal leave-one-out)
    pos = rev_sk[rev_sk["rating"] >= 4].dropna(subset=["author_id"]).copy()
    pos = pos.sort_values("submission_time")
    # Deduplicate author-product keeping latest
    pos = pos.drop_duplicates(subset=["author_id", "item_idx"], keep="last")

    user_counts = pos.groupby("author_id").size()
    multi_users = user_counts[user_counts >= 2].index.values

    rng = np.random.default_rng(RANDOM_STATE)
    eval_users = rng.choice(multi_users, size=min(1500, len(multi_users)), replace=False)
    eval_set = set(eval_users)
    eval_pos = pos[pos["author_id"].isin(eval_set)].copy()

    # Hold out the LAST positive interaction for each evaluation user
    test_rows = eval_pos.groupby("author_id", as_index=False).tail(1)
    train_pos = pos.drop(index=test_rows.index)

    # Compute skin-type suitability scores strictly from TRAIN interactions (smoothed positive rate)
    skin_types = ["combination", "dry", "normal", "oily", "unknown"]
    global_pos_rate = float((rev_sk["rating"] >= 4).mean())
    st_scores = {}
    rev_train_mask = ~rev_sk.index.isin(test_rows.index)
    rev_tr = rev_sk.loc[rev_train_mask]
    rev_tr["is_pos"] = (rev_tr["rating"] >= 4).astype(float)
    for st in skin_types:
        sub = rev_tr[rev_tr["skin_type_clean"] == st]
        grp = sub.groupby("item_idx")["is_pos"].agg(["count", "sum"])
        arr = np.full(n_items, global_pos_rate, dtype=float)
        if len(grp):
            arr[grp.index.values] = (grp["sum"].values + 15.0 * global_pos_rate) / (grp["count"].values + 15.0)
        st_scores[st] = arr

    # Precompute item-item cosine similarity matrix (2420 x 2420 -> tiny & fast!)
    sim_mat = cosine_similarity(tfidf_mat, tfidf_mat).astype(np.float32)

    train_hist = (
        eval_pos.drop(index=test_rows.index)
        .groupby("author_id")["item_idx"]
        .apply(list)
        .to_dict()
    )

    K = 10
    rec_names = [
        "Popularity Baseline",
        "TF-IDF Content-Based",
        "Hybrid (Content + Skin-Type + Pop)",
    ]
    accum = {
        m: {"hits": [], "ndcg": [], "prec": [], "ild": [], "novelty": [], "items": set()}
        for m in rec_names
    }

    pop_order_base = pop_vec.copy()
    for _, row in test_rows.iterrows():
        uid = row["author_id"]
        target = int(row["item_idx"])
        hist = train_hist.get(uid, [])
        if not hist:
            continue
        st = row["skin_type_clean"]
        if st not in st_scores:
            st = "unknown"

        # Content score: mean cosine similarity to user's prior liked items
        content_s = sim_mat[hist].mean(axis=0)
        # Hybrid score: 0.55 Content + 0.25 Skin-Type Positive Rate + 0.20 Popularity
        # Normalize content slightly for balanced fusion
        c_max = content_s.max()
        content_norm = content_s / c_max if c_max > 0 else content_s
        hybrid_s = 0.55 * content_norm + 0.25 * st_scores[st] + 0.20 * pop_order_base

        scores_map = {
            "Popularity Baseline": pop_order_base.copy(),
            "TF-IDF Content-Based": content_s.copy(),
            "Hybrid (Content + Skin-Type + Pop)": hybrid_s.copy(),
        }

        for m, sc in scores_map.items():
            # Mask seen training items
            sc[hist] = -1e9
            topk = np.argpartition(sc, -K)[-K:]
            topk = topk[np.argsort(sc[topk])[::-1]]

            hit = 1.0 if target in topk else 0.0
            accum[m]["hits"].append(hit)
            accum[m]["prec"].append(hit / K)
            if hit:
                rank = int(np.where(topk == target)[0][0]) + 1
                accum[m]["ndcg"].append(1.0 / np.log2(rank + 1))
            else:
                accum[m]["ndcg"].append(0.0)

            accum[m]["items"].update(topk.tolist())
            accum[m]["novelty"].append(float(novelty_vec[topk].mean()))

            # Intra-list diversity (1 - mean pairwise cosine similarity)
            sub_sim = sim_mat[np.ix_(topk, topk)]
            iu = np.triu_indices(K, k=1)
            accum[m]["ild"].append(float(1.0 - sub_sim[iu].mean()))

    rec_results = {}
    for m in rec_names:
        d = accum[m]
        rec_results[m] = {
            "hit_rate_at_10": round(float(np.mean(d["hits"])), 4),
            "precision_at_10": round(float(np.mean(d["prec"])), 4),
            "recall_at_10": round(float(np.mean(d["hits"])), 4),  # leave-one-out: Recall@K == Hit@K
            "ndcg_at_10": round(float(np.mean(d["ndcg"])), 4),
            "catalog_coverage_at_10": round(float(len(d["items"]) / n_items), 4),
            "unique_items_recommended": int(len(d["items"])),
            "intra_list_diversity": round(float(np.mean(d["ild"])), 4),
            "mean_novelty_bits": round(float(np.mean(d["novelty"])), 4),
        }

    rec_meta = {
        "eval_users": int(len(test_rows)),
        "total_multi_interaction_users": int(len(multi_users)),
        "catalog_size": int(n_items),
        "tfidf_features": int(tfidf_mat.shape[1]),
        "k": K,
        "protocol": "Temporal Leave-One-Out (most recent positive interaction rating >= 4 held out)",
    }
    return rec_results, rec_meta


# ---------------------------------------------------------------------------
# 3. Chart Generation (7 High-Resolution Publication Figures)
# ---------------------------------------------------------------------------
def make_fig1_pipeline_flowchart():
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    ax.text(6.0, 4.25, "Six-Stage Model Evaluation & Validation Framework",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=PLUM)
    ax.text(6.0, 3.88, "End-to-end quality gates bridging technical validation with beauty & wellness business readiness",
            ha="center", va="center", fontsize=9.8, color=SLATE)

    stages = [
        ("STAGE 1", "Data Quality\n& Leakage Audit", "Schema checks\n0 dup IDs/rows\n100% join rate\nTrain-only stats", PLUM),
        ("STAGE 2", "Validation\nDesign", "Stratified 80/20\n5-Fold CV check\nTemporal LOO\nuser hold-out", PLUM_MID),
        ("STAGE 3", "Multi-Metric\nEvaluation", "ROC-AUC, PR-AUC\nF1, Recall, Brier\nHit@10, NDCG@10\nCoverage & ILD", SAGE),
        ("STAGE 4", "Segment &\nFairness Audit", "Skin type parity\nPrice band check\nCold-start slice\nAllergen rules", "#2B6CB0"),
        ("STAGE 5", "Online A/B\nExperiment", "Control vs Hybrid\nReturn rate KPI\nConversion lift\nGuardrail alerts", CORAL),
        ("STAGE 6", "Monitoring &\nGovernance", "PSI drift checks\nRe-train cadence\nFeedback loop\nClaim safety", AMBER),
    ]

    xs = [0.25, 2.20, 4.15, 6.10, 8.05, 10.00]
    box_w, box_h = 1.72, 2.45
    y0 = 0.92

    for i, (tag, title, bullets, color) in enumerate(stages):
        x = xs[i]
        # Shadow
        ax.add_patch(FancyBboxPatch((x + 0.04, y0 - 0.04), box_w, box_h,
                                    boxstyle="round,pad=0.06,rounding_size=0.14",
                                    facecolor="#E2E8F0", edgecolor="none", zorder=1))
        # Main card
        ax.add_patch(FancyBboxPatch((x, y0), box_w, box_h,
                                    boxstyle="round,pad=0.06,rounding_size=0.14",
                                    facecolor=WHITE, edgecolor=color, linewidth=1.6, zorder=2))
        # Header band
        ax.add_patch(FancyBboxPatch((x, y0 + box_h - 0.50), box_w, 0.50,
                                    boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=color, edgecolor="none", zorder=3))
        ax.text(x + box_w / 2, y0 + box_h - 0.25, tag,
                ha="center", va="center", fontsize=8.8, fontweight="bold", color=WHITE, zorder=4)
        ax.text(x + box_w / 2, y0 + box_h - 0.95, title,
                ha="center", va="center", fontsize=9.8, fontweight="bold", color=PLUM, zorder=4)
        ax.plot([x + 0.22, x + box_w - 0.22], [y0 + 1.15, y0 + 1.15], color="#E2E8F0", lw=1.0, zorder=3)
        ax.text(x + box_w / 2, y0 + 0.56, bullets,
                ha="center", va="center", fontsize=7.9, color=SLATE, linespacing=1.42, zorder=4)

        if i < len(stages) - 1:
            arr = FancyArrowPatch((x + box_w + 0.06, y0 + box_h / 2),
                                  (xs[i + 1] - 0.06, y0 + box_h / 2),
                                  arrowstyle="-|>,head_length=6,head_width=4",
                                  color=PLUM_MID, linewidth=1.6, zorder=5)
            ax.add_patch(arr)

    # Bottom governance bar
    ax.add_patch(FancyBboxPatch((0.25, 0.20), 11.47, 0.45,
                                boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=BLUSH_BG, edgecolor="#E2D5D3", linewidth=1.0, zorder=1))
    ax.text(6.0, 0.425,
            "Decision Gate Principle:  Offline Lift  +  Segment Parity  +  No Allergen Filter Violations  →  Cleared for Controlled Live A/B Test",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=PLUM)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_evaluation_pipeline_flowchart.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_roc_pr_curves(curve_data: dict, base_rate: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    colors = {
        "Pre-Purchase Logistic Regression": AMBER,
        "Pre-Purchase Random Forest": SAGE,
        "Pre-Purchase Gradient Boosting": PLUM,
        "Post-Review Sentiment (TF-IDF + LR)": CORAL,
    }
    styles = {
        "Pre-Purchase Logistic Regression": "--",
        "Pre-Purchase Random Forest": "-",
        "Pre-Purchase Gradient Boosting": "-",
        "Post-Review Sentiment (TF-IDF + LR)": "-",
    }

    for name, d in curve_data.items():
        short = name.replace("Pre-Purchase ", "Pre-Purch: ").replace("Post-Review ", "Post-Rev: ")
        ax1.plot(d["fpr"], d["tpr"], color=colors[name], linestyle=styles[name], lw=2.1,
                 label=f"{short} (AUC = {d['auc']:.3f})")
        ax2.plot(d["rec"], d["prec"], color=colors[name], linestyle=styles[name], lw=2.1,
                 label=f"{short} (AP = {d['pr_auc']:.3f})")

    ax1.plot([0, 1], [0, 1], color=MUTED, linestyle=":", lw=1.2, label="Random Chance (AUC = 0.500)")
    ax1.set_title("ROC Curves — Mismatch Risk Detection")
    ax1.set_xlabel("False Positive Rate (1 − Specificity)")
    ax1.set_ylabel("True Positive Rate (Mismatch Recall)")
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor=WHITE, edgecolor="#E2E8F0")

    ax2.axhline(base_rate, color=MUTED, linestyle=":", lw=1.2, label=f"No-Skill Baseline (AP = {base_rate:.3f})")
    ax2.set_title("Precision-Recall Curves — Imbalanced Risk")
    ax2.set_xlabel("Recall (Share of Mismatches Caught)")
    ax2.set_ylabel("Precision (True Mismatch Rate When Flagged)")
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor=WHITE, edgecolor="#E2E8F0")

    fig.suptitle("Classifier Discrimination Performance (Held-Out 20% Test Split)",
                 fontsize=13.5, fontweight="bold", color=PLUM, y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_confusion_matrices(clf_results: dict):
    pairs = [
        ("Pre-Purchase Gradient Boosting", "Pre-Purchase Mismatch Risk\n(Gradient Boosting, Threshold = 0.50)"),
        ("Post-Review Sentiment (TF-IDF + LR)", "Post-Review Sentiment Monitor\n(TF-IDF + LogReg, Threshold = 0.50)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    labels = [
        ["True Negative\n(Satisfied, Kept)", "False Positive\n(False Alarm)"],
        ["False Negative\n(Missed Mismatch!)", "True Positive\n(Caught Mismatch)"],
    ]

    for ax, (key, title) in zip(axes, pairs):
        cm = np.array(clf_results[key]["confusion_matrix"])
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cm_norm, cmap="PuBuGn", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                val_color = WHITE if cm_norm[i, j] > 0.55 else PLUM
                ax.text(j, i, f"{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)\n{labels[i][j]}",
                        ha="center", va="center", color=val_color, fontsize=8.8, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Predicted\nSatisfied (0)", "Predicted\nMismatch (1)"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual\nSatisfied (0)", "Actual\nMismatch (1)"])
        ax.set_title(title, pad=10)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle("Confusion Matrices Annotated with Business Outcomes",
                 fontsize=13.5, fontweight="bold", color=PLUM, y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_recommender_comparison(rec_results: dict):
    models = list(rec_results.keys())
    short_labels = ["Popularity\n(W5)", "TF-IDF\nContent (W5)", "Hybrid\nPrototype"]
    colors = [AMBER, CORAL, SAGE]

    metrics = [
        ("hit_rate_at_10", "Hit Rate @ 10\n(Higher = Better)", True),
        ("ndcg_at_10", "NDCG @ 10\n(Ranking Quality)", True),
        ("catalog_coverage_at_10", "Catalog Coverage @ 10\n(% of Skincare SKUs)", True),
        ("intra_list_diversity", "Intra-List Diversity\n(1 − Mean Pairwise Sim)", False),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 4.3))
    for ax, (m_key, m_title, is_pct) in zip(axes, metrics):
        vals = [rec_results[m][m_key] * (100 if is_pct else 1) for m in models]
        bars = ax.bar(short_labels, vals, color=colors, width=0.58, edgecolor="none", zorder=3)
        ax.set_title(m_title, fontsize=10.2, fontweight="bold", color=PLUM, pad=10)
        ax.grid(axis="y", alpha=0.6, zorder=0)
        ymax = max(vals) * 1.28 if max(vals) > 0 else 1
        ax.set_ylim(0, ymax)
        for b, v in zip(bars, vals):
            fmt = f"{v:.1f}%" if is_pct else f"{v:.3f}"
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.03, fmt,
                    ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PLUM)
        ax.tick_params(axis="x", labelsize=8.0)

    fig.suptitle("Offline Top-10 Recommender Evaluation (Temporal Leave-One-Out)",
                 fontsize=13.5, fontweight="bold", color=PLUM, y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_recommender_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_segment_performance(segment_metrics: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Skin Type Panel
    st_order = [k for k in ["combination", "dry", "normal", "oily", "unknown"] if k in segment_metrics["skin_type"]]
    x = np.arange(len(st_order))
    w = 0.25
    mm = [segment_metrics["skin_type"][k]["mismatch_rate"] * 100 for k in st_order]
    auc = [segment_metrics["skin_type"][k]["roc_auc"] * 100 for k in st_order]
    rec = [segment_metrics["skin_type"][k]["recall"] * 100 for k in st_order]

    ax1.bar(x - w, mm, w, label="Actual Mismatch Rate (%)", color=CORAL, zorder=3)
    ax1.bar(x, auc, w, label="Model ROC-AUC (×100)", color=PLUM, zorder=3)
    ax1.bar(x + w, rec, w, label="Mismatch Recall (%)", color=SAGE, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([k.title() for k in st_order])
    ax1.set_ylabel("Percentage / Score (×100)")
    ax1.set_title("Fairness Audit by Self-Reported Skin Type")
    ax1.set_ylim(0, 100)
    ax1.grid(axis="y", alpha=0.6, zorder=0)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Price Band Panel
    pb_order = [k for k in ["budget", "mid", "premium"] if k in segment_metrics["price_band"]]
    x2 = np.arange(len(pb_order))
    mm2 = [segment_metrics["price_band"][k]["mismatch_rate"] * 100 for k in pb_order]
    auc2 = [segment_metrics["price_band"][k]["roc_auc"] * 100 for k in pb_order]
    rec2 = [segment_metrics["price_band"][k]["recall"] * 100 for k in pb_order]

    b1 = ax2.bar(x2 - w, mm2, w, label="Actual Mismatch Rate (%)", color=CORAL, zorder=3)
    b2 = ax2.bar(x2, auc2, w, label="Model ROC-AUC (×100)", color=PLUM, zorder=3)
    b3 = ax2.bar(x2 + w, rec2, w, label="Mismatch Recall (%)", color=SAGE, zorder=3)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color=SLATE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([k.title() for k in pb_order])
    ax2.set_ylabel("Percentage / Score (×100)")
    ax2.set_title("Performance Parity by Product Price Band")
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", alpha=0.6, zorder=0)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Segment-Level Model Stability & Consumer Fairness Audit",
                 fontsize=13.5, fontweight="bold", color=PLUM, y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_segment_performance_skintype.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig6_feature_importance(top_features: list, top_sentiment_terms: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9))

    # Left: RF Pre-Purchase Feature Importances
    label_map = {
        "train_sp_mismatch_rate": "Skin-Type × Product Mismatch History",
        "train_prod_mismatch_rate": "Product Historical Mismatch Rate",
        "train_prod_avg_rating": "Product Historical Avg Rating",
        "popularity_log": "Popularity (log Loves Count)",
        "review_volume_log": "Review Volume (log Count)",
        "price_log": "Price (log USD)",
        "ingredient_count": "Ingredient List Length",
        "mentions_fragrance": "Contains Fragrance/Parfum",
        "mentions_niacinamide": "Contains Niacinamide",
        "mentions_glycerin": "Contains Glycerin",
        "mentions_hyaluronic_acid": "Contains Hyaluronic Acid",
        "mentions_retinol": "Contains Retinol/Retinal",
        "mentions_salicylic_acid": "Contains Salicylic Acid",
    }
    top10 = top_features[:10][::-1]
    names = [label_map.get(d["feature"], d["feature"].replace("_", " ").replace("clean ", "").title()) for d in top10]
    vals = [d["importance"] * 100 for d in top10]
    ax1.barh(names, vals, color=PLUM_MID, zorder=3)
    ax1.set_xlabel("Relative Importance (%)")
    ax1.set_title("Top Pre-Purchase Mismatch Risk Drivers\n(Random Forest Feature Importance)")
    ax1.grid(axis="x", alpha=0.6, zorder=0)
    for i, v in enumerate(vals):
        ax1.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8.3, color=PLUM, fontweight="bold")

    # Right: Sentiment TF-IDF coefficients (top 6 mismatch vs top 6 satisfaction)
    neg_terms = top_sentiment_terms["mismatch_signals"][:6][::-1]
    pos_terms = top_sentiment_terms["satisfaction_signals"][:6]
    comb_terms = [x["term"] for x in neg_terms] + [x["term"] for x in pos_terms]
    comb_vals = [x["coef"] for x in neg_terms] + [x["coef"] for x in pos_terms]
    comb_colors = [CORAL] * len(neg_terms) + [SAGE] * len(pos_terms)
    ax2.barh(comb_terms, comb_vals, color=comb_colors, zorder=3)
    ax2.axvline(0, color=PLUM, lw=1.0)
    ax2.set_xlabel("Log-Odds Coefficient (+ Mismatch  |  − Satisfied)")
    ax2.set_title("Top Review Language Signals\n(TF-IDF Sentiment Classifier)")
    ax2.grid(axis="x", alpha=0.6, zorder=0)
    p_neg = mpatches.Patch(color=CORAL, label="Mismatch Signal (+)")
    p_pos = mpatches.Patch(color=SAGE, label="Satisfaction Signal (−)")
    ax2.legend(handles=[p_neg, p_pos], loc="lower right", fontsize=8.0)

    fig.suptitle("What Drives Online Skincare Product Mismatch?",
                 fontsize=13.5, fontweight="bold", color=PLUM, y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_feature_importance_mismatch.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig7_business_impact_projection(avg_price: float, baseline_mismatch_rate: float):
    """Illustrative scenario projection per 100,000 skincare orders."""
    orders = 100_000
    # Illustrative unit economics:
    # Return/dissatisfaction handling cost ~ $18 (reverse logistics + refund friction) + avg product value portion
    # Conservative: 10% relative reduction in mismatches; Moderate: 20%; Target: 30%
    scenarios = ["Conservative\n(10% Mismatch Cut)", "Moderate\n(20% Mismatch Cut)", "Target Hybrid\n(30% Mismatch Cut)"]
    rel_cuts = [0.10, 0.20, 0.30]
    conv_lifts_pct = [1.5, 3.0, 5.0]  # illustrative % uplift in add-to-cart / repeat purchase

    base_mismatches = orders * baseline_mismatch_rate
    # Assume 25% of dissatisfied mismatches trigger a costly return / refund event
    return_trigger_rate = 0.25
    cost_per_return = avg_price + 14.0  # item value + processing/shipping friction

    avoided_mismatches = [base_mismatches * c for c in rel_cuts]
    avoided_returns = [m * return_trigger_rate for m in avoided_mismatches]
    revenue_protected_k = [(r * cost_per_return) / 1e3 for r in avoided_returns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    colors = [AMBER, SAGE, PLUM]

    bars1 = ax1.bar(scenarios, avoided_returns, color=colors, width=0.55, zorder=3)
    ax1.set_title("Avoided Skincare Returns\n(per 100,000 Orders)")
    ax1.set_ylabel("Estimated Returns Avoided")
    ax1.grid(axis="y", alpha=0.6, zorder=0)
    ax1.set_ylim(0, max(avoided_returns) * 1.28)
    for b, v in zip(bars1, avoided_returns):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(avoided_returns) * 0.03, f"{int(round(v)):,}",
                 ha="center", va="bottom", fontweight="bold", color=PLUM, fontsize=9.5)

    bars2 = ax2.bar(scenarios, revenue_protected_k, color=colors, width=0.55, zorder=3)
    ax2.set_title("Estimated Return-Cost Savings\n($ Thousands per 100,000 Orders)")
    ax2.set_ylabel("Protected Margin ($K USD)")
    ax2.grid(axis="y", alpha=0.6, zorder=0)
    ax2.set_ylim(0, max(revenue_protected_k) * 1.30)
    for b, v, cl in zip(bars2, revenue_protected_k, conv_lifts_pct):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(revenue_protected_k) * 0.03,
                 f"${v:.1f}K\n(+{cl:.1f}% CVR*)", ha="center", va="bottom",
                 fontweight="bold", color=PLUM, fontsize=8.8, parse_math=False)

    fig.suptitle("Illustrative Business Impact Scenarios — Hybrid Recommender Rollout",
                 fontsize=13.0, fontweight="bold", color=PLUM, y=1.03)
    fig.text(0.5, -0.04,
             f"*Illustrative planning estimates assuming mean skincare price ${avg_price:.2f}, "
             f"baseline mismatch rate {baseline_mismatch_rate*100:.1f}%, 25% return trigger on mismatches, and $14 handling friction.",
             ha="center", fontsize=8.0, style="italic", color=SLATE, parse_math=False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_business_impact_projection.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "assumptions": {
            "orders": orders,
            "avg_skincare_price_usd": round(float(avg_price), 2),
            "baseline_mismatch_rate": round(float(baseline_mismatch_rate), 4),
            "return_trigger_rate": return_trigger_rate,
            "handling_cost_usd": 14.0,
        },
        "scenarios": [
            {
                "name": s.replace("\n", " "),
                "relative_mismatch_reduction": c,
                "avoided_mismatches": int(round(am)),
                "avoided_returns": int(round(ar)),
                "savings_usd": int(round(rm * 1e3)),
                "illustrative_cvr_lift_pct": cl,
            }
            for s, c, am, ar, rm, cl in zip(scenarios, rel_cuts, avoided_mismatches, avoided_returns, revenue_protected_k, conv_lifts_pct)
        ],
    }


def main():
    print("Loading Sephora catalog and review files...")
    all_products, skincare_products, reviews, file_counts = load_data()
    print(f"Loaded {len(all_products):,} products ({len(skincare_products):,} skincare), "
          f"{len(reviews):,} reviews across {len(file_counts)} files.")

    print("Running supervised classification evaluation (Pre-Purchase & Post-Review)...")
    clf_results, cv_summary, segment_metrics, top_features, top_sentiment_terms, curve_data, y_test, clf_meta = (
        evaluate_classifiers(skincare_products, reviews)
    )

    print("Running offline Top-10 recommender evaluation (Temporal Leave-One-Out)...")
    rec_results, rec_meta = evaluate_recommenders(skincare_products, reviews)

    avg_price = float(pd.to_numeric(skincare_products["price_usd"], errors="coerce").mean())
    base_mm = clf_meta["overall_mismatch_rate"]

    print("Generating 7 publication-grade figures (300 DPI)...")
    make_fig1_pipeline_flowchart()
    make_fig2_roc_pr_curves(curve_data, base_mm)
    make_fig3_confusion_matrices(clf_results)
    make_fig4_recommender_comparison(rec_results)
    make_fig5_segment_performance(segment_metrics)
    make_fig6_feature_importance(top_features, top_sentiment_terms)
    biz_proj = make_fig7_business_impact_projection(avg_price, base_mm)

    payload = {
        "data_inventory": {
            "total_catalog_products": int(len(all_products)),
            "skincare_products": int(len(skincare_products)),
            "review_files_loaded_in_week6": file_counts,
            "total_reviews_loaded_in_week6": int(len(reviews)),
            "week4_full_dataset_reviews": 1094411,
            "week4_full_dataset_files": 5,
            "note": "reviews_0-250.csv was included in Week 4 aggregates (1,094,411 reviews) but is not present in data/ currently; Week 6 live modeling uses the 4 available review CSVs.",
        },
        "classification_meta": clf_meta,
        "classification_results": clf_results,
        "cross_validation": cv_summary,
        "segment_metrics": segment_metrics,
        "top_features": top_features,
        "top_sentiment_terms": top_sentiment_terms,
        "recommender_meta": rec_meta,
        "recommender_results": rec_results,
        "business_projections": biz_proj,
    }
    out_json = OUT_DIR / "evaluation_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved figures -> {FIG_DIR}")
    print("\n--- Quick Summary ---")
    for m, d in clf_results.items():
        print(f"  {m:38s} | AUC={d['roc_auc']:.4f}  F1={d['f1']:.4f}  Rec={d['recall']:.4f}  Prec={d['precision']:.4f}  Acc={d['accuracy']:.4f}")
    print("\n--- Recommender Top-10 ---")
    for m, d in rec_results.items():
        print(f"  {m:38s} | Hit@10={d['hit_rate_at_10']:.4f}  NDCG@10={d['ndcg_at_10']:.4f}  Cov={d['catalog_coverage_at_10']*100:.1f}%  ILD={d['intra_list_diversity']:.4f}")


if __name__ == "__main__":
    main()
