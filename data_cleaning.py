#!/usr/bin/env python3
"""
Data Cleaning Pipeline - Beauty / Skincare Products + Reviews (Sephora dataset)
===============================================================================
Input  : archive.zip  ->  product_info.csv + reviews_*.csv (6 files)
Output : cleaned_output/products_cleaned.csv
         cleaned_output/reviews_cleaned.csv
         cleaned_output/before_after_summary.csv
         cleaned_output/cleaning_report.txt

Steps
  1. Dataset load karna (Pandas)
  2. Missing values identify + handle
  3. Duplicate records remove
  4. Incorrect ratings & prices detect + fix
  5. Outliers detect (IQR method)
  6. Categories & ingredient names standardize
  7. Review text clean
  8. Cleaned dataset CSV mein save
  9. Before/after results + validation checks

Run:
    python data_cleaning.py                         # archive.zip in same folder
    python data_cleaning.py --zip path/to/archive.zip --out cleaned_output

Needs: pandas, numpy   (pip install pandas numpy)
"""

import argparse
import gc
import warnings
import ast
import html
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=SyntaxWarning)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 100)

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
IQR_K = 1.5                      # standard Tukey fence multiplier
DROP_COL_MISSING_PCT = 80.0      # drop columns with more than this % missing ...
PROTECTED_COLS = {               # ... except these (NaN there means "not applicable")
    "sale_price_usd", "value_price_usd", "child_max_price", "child_min_price",
}

PRODUCT_CATEGORY_COLS = ["primary_category", "secondary_category", "tertiary_category"]
REVIEW_CATEGORY_COLS = ["skin_tone", "eye_color", "skin_type", "hair_color"]

# Ingredient synonyms -> one standard name
INGREDIENT_SYNONYMS = {
    "aqua": "water", "eau": "water", "aqua/water": "water", "water/aqua": "water",
    "water (aqua)": "water", "aqua (water)": "water", "water/eau": "water",
    "water/aqua/eau": "water", "aqua/water/eau": "water",
    "parfum": "fragrance", "parfum (fragrance)": "fragrance",
    "fragrance (parfum)": "fragrance", "parfum/fragrance": "fragrance",
    "fragrance/parfum": "fragrance",
}

REPORT_LINES = []


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def log(msg=""):
    """print + keep a copy for cleaning_report.txt"""
    print(msg)
    REPORT_LINES.append(str(msg))


def section(title):
    log("\n" + "=" * 78)
    log(title)
    log("=" * 78)


def iqr_bounds(s, k=IQR_K):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def missing_table(df, title):
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    t = pd.DataFrame({"missing": miss, "pct": (miss / len(df) * 100).round(2)})
    log(f"\n{title}")
    log(t.to_string() if len(t) else "  (no missing values)")
    return t


# --------------------------------------------------------------------------- #
# Snapshot used for BEFORE / AFTER comparison (same definitions on both)
# --------------------------------------------------------------------------- #
def n_unique(series):
    """unique values, ignoring NaN and our 'Unknown' placeholder"""
    return series.dropna().loc[lambda v: ~v.astype(str).str.lower().eq("unknown")].nunique()


def snapshot_products(p):
    rating = pd.to_numeric(p["rating"], errors="coerce")
    price = pd.to_numeric(p["price_usd"], errors="coerce")
    sale = pd.to_numeric(p.get("sale_price_usd"), errors="coerce")
    value = pd.to_numeric(p.get("value_price_usd"), errors="coerce")
    ing_col = "ingredients_clean" if "ingredients_clean" in p else "ingredients"
    return {
        "[products] rows": len(p),
        "[products] columns": p.shape[1],
        "[products] total missing cells": int(p.isna().sum().sum()),
        "[products] duplicate rows": int(p.duplicated().sum()),
        "[products] duplicate product_id": int(p["product_id"].duplicated().sum()),
        "[products] invalid ratings (not in 1-5)": int(((rating < 1) | (rating > 5)).sum()),
        "[products] invalid prices (<=0 / missing)": int(((price <= 0) | price.isna()).sum()),
        "[products] sale_price >= price": int((sale >= price).sum()),
        "[products] value_price < price": int((value < price).sum()),
        "[products] unique primary_category": n_unique(p["primary_category"]),
        "[products] unique secondary_category": n_unique(p["secondary_category"]),
        "[products] unique tertiary_category": n_unique(p["tertiary_category"]),
        "[products] unique brand_name": n_unique(p["brand_name"]),
        "[products] ingredients still in raw list-string form": int(
            p[ing_col].astype(str).str.startswith("[").sum()
        ),
    }


def snapshot_reviews(r, text_col):
    rating = pd.to_numeric(r["rating"], errors="coerce")
    price = pd.to_numeric(r["price_usd"], errors="coerce")
    dates = pd.to_datetime(r["submission_time"], errors="coerce")
    txt = r[text_col].astype(str)
    return {
        "[reviews] rows": len(r),
        "[reviews] columns": r.shape[1],
        "[reviews] total missing cells": int(r.isna().sum().sum()),
        "[reviews] fully duplicate rows": int(r.duplicated().sum()),
        "[reviews] duplicate (author, product, date, text)": int(
            r.duplicated(["author_id", "product_id", "submission_time", text_col]).sum()
        ),
        "[reviews] missing review text": int(r[text_col].isna().sum()),
        "[reviews] invalid ratings (not integer 1-5)": int(
            (~rating.isin([1, 2, 3, 4, 5])).sum()
        ),
        "[reviews] invalid prices (<=0 / missing)": int(((price <= 0) | price.isna()).sum()),
        "[reviews] unparseable / future dates": int(
            (dates.isna() | (dates > pd.Timestamp.today())).sum()
        ),
        "[reviews] texts with HTML tags": int(txt.str.contains(r"<[^>]+>", regex=True).sum()),
        "[reviews] texts with URLs": int(txt.str.contains(r"https?://|www\.", regex=True).sum()),
        "[reviews] unique eye_color": n_unique(r["eye_color"]),
        "[reviews] unique skin_tone": n_unique(r["skin_tone"]),
        "[reviews] unique skin_type": n_unique(r["skin_type"]),
        "[reviews] unique hair_color": n_unique(r["hair_color"]),
    }


# --------------------------------------------------------------------------- #
# STEP 1 - Load
# --------------------------------------------------------------------------- #
def load_data(zip_path):
    section("STEP 1: LOAD DATASET (Pandas)")
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        prod_name = next(n for n in names if "product_info" in n)
        review_names = sorted(n for n in names if "reviews_" in n)

        products = pd.read_csv(zf.open(prod_name), dtype={"product_id": str})
        log(f"products : {prod_name:<28} shape={products.shape}")

        parts = []
        for n in review_names:
            part = pd.read_csv(
                zf.open(n), low_memory=False,
                dtype={"author_id": str, "product_id": str},
            )
            log(f"reviews  : {n:<28} shape={part.shape}")
            parts.append(part)
    reviews = pd.concat(parts, ignore_index=True)
    # 'Unnamed: 0' is just the old row-index of each file -> useless
    reviews = reviews.drop(columns=[c for c in reviews if c.startswith("Unnamed")])
    log(f"reviews combined shape = {reviews.shape}")

    log("\nproducts dtypes:\n" + products.dtypes.to_string())
    log("\nproducts head:\n" + products.head(3).T.to_string())
    log("\nreviews head:\n" + reviews.head(2).T.to_string())
    return products, reviews


# --------------------------------------------------------------------------- #
# STEP 2 - Missing values
# --------------------------------------------------------------------------- #
def handle_missing_products(p):
    section("STEP 2a: MISSING VALUES - PRODUCTS")
    missing_table(p, "Missing values BEFORE:")

    # (i) columns that are almost empty (and not 'not-applicable' type) -> drop
    pct = p.isna().mean() * 100
    drop_cols = [c for c in p if pct[c] > DROP_COL_MISSING_PCT and c not in PROTECTED_COLS]
    if drop_cols:
        p = p.drop(columns=drop_cols)
        log(f"\nDropped columns with >{DROP_COL_MISSING_PCT:.0f}% missing: {drop_cols}")

    # (ii) no reviews => reviews count = 0 ; rating is left NaN (don't invent a rating)
    p["has_reviews"] = p["reviews"].notna()
    p["reviews"] = p["reviews"].fillna(0).astype(int)

    # (iii) descriptive text/categorical columns -> 'Unknown'
    for c in PRODUCT_CATEGORY_COLS + ["size", "variation_type", "variation_value"]:
        if c in p:
            p[c] = p[c].fillna("Unknown")

    # (iv) list-like text columns -> empty string (parsed in step 6)
    for c in ["ingredients", "highlights"]:
        p[c] = p[c].fillna("")

    # (v) price columns: NaN here simply means "no sale / no value price" -> keep NaN,
    #     but add a clean boolean flag
    p["is_on_sale"] = p["sale_price_usd"].notna()

    log("\nRules applied: rating NaN kept (no reviews), reviews NaN->0, categories/size NaN->'Unknown',")
    log("ingredients/highlights NaN->'' ; sale/value/child prices NaN are legitimate (not applicable).")
    missing_table(p, "Missing values AFTER (remaining are legitimate NaNs):")
    return p


def handle_missing_reviews(r):
    section("STEP 2b: MISSING VALUES - REVIEWS")
    missing_table(r, "Missing values BEFORE:")

    n0 = len(r)
    r = r.dropna(subset=["review_text"]).copy()          # a review without text is useless
    log(f"\nDropped {n0 - len(r):,} rows with missing review_text")

    r["review_title"] = r["review_title"].fillna("")
    for c in REVIEW_CATEGORY_COLS:
        r[c] = r[c].fillna("unknown")
    # is_recommended: keep NaN (unknown) but as nullable int, don't guess
    r["is_recommended"] = r["is_recommended"].astype("Int8")
    # helpfulness NaN = nobody voted -> it is recomputed in step 4

    missing_table(r, "Missing values AFTER (is_recommended / helpfulness NaN = genuinely unknown):")
    return r


# --------------------------------------------------------------------------- #
# STEP 3 - Duplicates
# --------------------------------------------------------------------------- #
def remove_duplicates_products(p):
    section("STEP 3a: DUPLICATES - PRODUCTS")
    n0 = len(p)
    full = int(p.duplicated().sum())
    pid = int(p["product_id"].duplicated().sum())
    log(f"Fully duplicate rows: {full} | duplicate product_id: {pid}")
    p = p.drop_duplicates()
    p = p.drop_duplicates(subset="product_id", keep="first")
    log(f"Removed {n0 - len(p)} rows -> {len(p):,} remain")
    return p


def remove_duplicates_reviews(r):
    section("STEP 3b: DUPLICATES - REVIEWS")
    n0 = len(r)
    full = int(r.duplicated().sum())
    key = ["author_id", "product_id", "submission_time", "review_text"]
    keyd = int(r.duplicated(key).sum())
    log(f"Fully duplicate rows: {full:,} | same author+product+date+text: {keyd:,}")
    r = r.drop_duplicates()
    r = r.drop_duplicates(subset=key, keep="first")
    log(f"Removed {n0 - len(r):,} rows -> {len(r):,} remain")
    return r


# --------------------------------------------------------------------------- #
# STEP 4 - Incorrect ratings & prices
# --------------------------------------------------------------------------- #
def fix_invalid_products(p):
    section("STEP 4a: INCORRECT RATINGS / PRICES - PRODUCTS")
    bad_rating = (p["rating"] < 1) | (p["rating"] > 5)
    log(f"rating outside 1-5            : {int(bad_rating.sum())}  -> set to NaN")
    p.loc[bad_rating, "rating"] = np.nan

    for c in ["reviews", "loves_count"]:
        neg = p[c] < 0
        log(f"negative {c:<21}: {int(neg.sum())}  -> set to 0")
        p.loc[neg, c] = 0

    bad_price = p["price_usd"].isna() | (p["price_usd"] <= 0)
    log(f"price_usd missing or <= 0     : {int(bad_price.sum())}  -> rows dropped")
    p = p.loc[~bad_price].copy()

    sale_bad = p["sale_price_usd"] >= p["price_usd"]
    log(f"sale_price >= list price      : {int(sale_bad.sum())}  -> sale price set to NaN")
    p.loc[sale_bad, "sale_price_usd"] = np.nan
    p["is_on_sale"] = p["sale_price_usd"].notna()

    value_bad = p["value_price_usd"] < p["price_usd"]
    log(f"value_price < price (illogical): {int(value_bad.sum())}  -> value price set to NaN")
    p.loc[value_bad, "value_price_usd"] = np.nan

    swap = p["child_min_price"] > p["child_max_price"]
    log(f"child_min_price > child_max   : {int(swap.sum())}  -> swapped")
    p.loc[swap, ["child_min_price", "child_max_price"]] = p.loc[
        swap, ["child_max_price", "child_min_price"]
    ].values
    return p


def fix_invalid_reviews(r, valid_product_ids):
    section("STEP 4b: INCORRECT RATINGS / PRICES - REVIEWS")
    rating = pd.to_numeric(r["rating"], errors="coerce")
    bad = ~rating.isin([1, 2, 3, 4, 5])
    log(f"rating not an integer in 1-5  : {int(bad.sum())}  -> rows dropped")
    r = r.loc[~bad].copy()
    r["rating"] = rating.loc[r.index].astype(int)

    bad_price = r["price_usd"].isna() | (r["price_usd"] <= 0)
    log(f"price_usd missing or <= 0     : {int(bad_price.sum())}  -> rows dropped")
    r = r.loc[~bad_price].copy()

    # dates
    r["submission_time"] = pd.to_datetime(r["submission_time"], errors="coerce")
    bad_date = r["submission_time"].isna() | (r["submission_time"] > pd.Timestamp.today())
    log(f"unparseable / future dates    : {int(bad_date.sum())}  -> rows dropped")
    r = r.loc[~bad_date].copy()

    # feedback counts must be consistent: total = pos + neg ; helpfulness = pos / total
    for c in ["total_feedback_count", "total_neg_feedback_count", "total_pos_feedback_count"]:
        r[c] = r[c].clip(lower=0)
    mismatch = r["total_feedback_count"] != (
        r["total_pos_feedback_count"] + r["total_neg_feedback_count"]
    )
    log(f"total_feedback != pos + neg   : {int(mismatch.sum())}  -> total recomputed")
    r.loc[mismatch, "total_feedback_count"] = (
        r.loc[mismatch, "total_pos_feedback_count"] + r.loc[mismatch, "total_neg_feedback_count"]
    )
    tot = r["total_feedback_count"].replace(0, np.nan)
    recomputed = (r["total_pos_feedback_count"] / tot).round(6)
    diff = (recomputed - r["helpfulness"]).abs() > 0.01
    log(f"helpfulness inconsistent      : {int(diff.sum())}  -> recomputed (NaN when no votes)")
    r["helpfulness"] = recomputed

    # orphans: reviews whose product is not in the cleaned product table
    orphan = ~r["product_id"].isin(valid_product_ids)
    log(f"reviews of unknown products   : {int(orphan.sum())}  -> rows dropped")
    r = r.loc[~orphan].copy()
    return r


# --------------------------------------------------------------------------- #
# STEP 5 - Outliers (IQR)
# --------------------------------------------------------------------------- #
def flag_outliers(df, cols, title):
    section(title)
    rows = []
    for c in cols:
        s = df[c].dropna()
        lo, hi = iqr_bounds(s)
        flag = (df[c] < lo) | (df[c] > hi)
        df[f"{c}_outlier"] = flag.fillna(False)
        rows.append({
            "column": c, "Q1": s.quantile(.25), "Q3": s.quantile(.75),
            "IQR": s.quantile(.75) - s.quantile(.25),
            "lower_fence": lo, "upper_fence": hi,
            "n_outliers": int(flag.sum()), "pct": round(flag.mean() * 100, 2),
            "min": s.min(), "max": s.max(),
        })
    t = pd.DataFrame(rows).set_index("column").round(3)
    log(t.to_string())
    log(f"\nOutliers are only FLAGGED (<col>_outlier columns), not deleted: expensive sets / "
        f"viral products are real data, not errors. Filter on the flags if your model needs it.")
    return df


# --------------------------------------------------------------------------- #
# STEP 6 - Standardize categories & ingredient names
# --------------------------------------------------------------------------- #
def canonicalize(series, merge_plurals=True, and_to_ampersand=True):
    """
    Clean spaces/entities, then group values that only differ by case, punctuation,
    '&' vs 'and' or plural 's'  (e.g. 'BB & CC Cream' / 'BB & CC Creams') and replace
    them by the most frequent spelling.
    """
    s = series.astype("string").str.replace("&amp;", "&", regex=False)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    if and_to_ampersand:
        s = s.str.replace(r"\s+and\s+", " & ", case=False, regex=True)

    def key(v):
        k = re.sub(r"[^a-z0-9&]", "", v.lower())
        return k.rstrip("s") if merge_plurals and len(k) > 3 else k

    canon = {}
    for val in s.value_counts().index:             # most frequent spelling comes first
        canon.setdefault(key(val), val)
    return s.map(lambda v: canon[key(v)] if pd.notna(v) else v).astype(object)


def parse_list_string(x):
    """"['a', 'b']" (stored as text) -> ['a', 'b']"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    x = str(x).strip()
    if not x:
        return []
    if x.startswith("["):
        try:
            v = ast.literal_eval(x)
            return [str(i) for i in v] if isinstance(v, (list, tuple)) else [x]
        except (ValueError, SyntaxError):
            return [x.strip("[]")]
    return [x]


_HEADER_RE = re.compile(r"^(?:active|inactive|other|key)?\s*ingredients?\s*:\s*", re.I)
_SPLIT_RE = re.compile(r",(?![^()]*\))")      # comma NOT inside (...)


_MAYCONTAIN_RE = re.compile(r"^\(?may contain(?:/peut contenir)?\)?\s*:?\s*")


def clean_ingredients(raw):
    out, seen = [], set()
    for chunk in parse_list_string(raw):
        chunk = html.unescape(chunk).strip()
        if not chunk or chunk.endswith(":"):      # variant title like 'Capri Eau de Parfum:'
            continue
        chunk = _HEADER_RE.sub("", chunk)
        chunk = re.sub(r"<[^>]*>|\.?\s*br\s*/?>", " ", chunk)          # stray html / broken <br> tags
        chunk = re.sub(r"\+/-\s*(\([^)]*\))?\s*:?", " ", chunk)       # makeup shade marker '[+/- ...'
        chunk = re.sub(r"[\[\]]", ",", chunk)                        # brackets act as separators
        chunk = chunk.replace('"', "").replace("|", "/")
        for item in _SPLIT_RE.split(chunk):
            item = re.sub(r"[*\u2020\u2021\u2022]", "", item.lower())
            item = re.sub(r"\s+", " ", item).strip(" .;:-")
            item = _MAYCONTAIN_RE.sub("", item).strip(" .;:-")
            item = re.sub(r"^and\s+", "", item)
            item = INGREDIENT_SYNONYMS.get(item, item)
            if len(item) < 2 or len(item) > 120:   # empty / sentence-like junk
                continue
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


def standardize_products(p):
    section("STEP 6a: STANDARDIZE CATEGORIES & INGREDIENTS - PRODUCTS")
    before = {c: p[c].nunique() for c in PRODUCT_CATEGORY_COLS + ["brand_name"]}

    for c in PRODUCT_CATEGORY_COLS:
        p[c] = canonicalize(p[c])
    p["brand_name"] = canonicalize(p["brand_name"], merge_plurals=False, and_to_ampersand=False)
    p["product_name"] = p["product_name"].str.replace(r"\s+", " ", regex=True).str.strip()
    for c in ["size", "variation_type", "variation_value"]:
        p[c] = p[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    for c in before:
        log(f"{c:<20} unique values: {before[c]:>4} -> {p[c].nunique():>4}")

    # ingredients: text-of-a-list  ->  clean, lower-case, de-duplicated names
    ing = p["ingredients"].map(clean_ingredients)
    p["ingredient_count"] = ing.str.len()
    p["ingredients_clean"] = ing.map(" | ".join)
    hl = p["highlights"].map(lambda x: [h.strip().lower() for h in parse_list_string(x)])
    p["highlights_clean"] = hl.map(" | ".join)
    p = p.drop(columns=["ingredients", "highlights"])

    all_ing = pd.Series([i for lst in ing for i in lst])
    log(f"\nIngredient names: {all_ing.nunique():,} unique after cleaning "
        f"(avg {p['ingredient_count'].mean():.1f} per product)")
    log("Top 10 ingredients:\n" + all_ing.value_counts().head(10).to_string())
    return p


def standardize_reviews(r):
    section("STEP 6b: STANDARDIZE CATEGORIES - REVIEWS")
    before = {c: r[c].nunique() for c in REVIEW_CATEGORY_COLS}

    def camel_to_words(s):               # lightMedium -> light medium
        return s.str.replace(r"(?<=[a-z])(?=[A-Z])", " ", regex=True)

    for c in REVIEW_CATEGORY_COLS:
        r[c] = camel_to_words(r[c].astype(str)).str.lower().str.strip()
    r["eye_color"] = r["eye_color"].replace({"grey": "gray"})
    r["skin_tone"] = r["skin_tone"].replace({"not sure st": "unknown", "notsurest": "unknown"})
    r["brand_name"] = r["brand_name"].str.replace(r"\s+", " ", regex=True).str.strip()
    r["product_name"] = r["product_name"].str.replace(r"\s+", " ", regex=True).str.strip()

    for c in before:
        log(f"{c:<12} unique: {before[c]} -> {r[c].nunique()}   {sorted(r[c].unique())}")
    return r


# --------------------------------------------------------------------------- #
# STEP 7 - Review text cleaning
# --------------------------------------------------------------------------- #
_EMOJI_RE = (
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE00-\uFE0F\u200d\u2190-\u21FF]"
)


def clean_text(s):
    """lower-case, remove HTML / URLs / emails / emojis / control chars, squeeze repeats"""
    s = s.fillna("").astype(str).map(html.unescape)
    s = s.str.replace(r"<[^>]+>", " ", regex=True)                      # html tags
    s = s.str.replace(r"https?://\S+|www\.\S+", " ", regex=True)        # urls
    s = s.str.replace(r"\S+@\S+\.\S+", " ", regex=True)                 # emails
    s = s.str.replace("[\u2018\u2019\u00b4`]", "'", regex=True)         # curly quotes
    s = s.str.replace("[\u201c\u201d]", '"', regex=True)
    s = s.str.replace(_EMOJI_RE, " ", regex=True)                       # emojis
    s = s.str.replace(r"[\x00-\x1f\x7f]", " ", regex=True)              # control chars / \n \t
    s = s.str.replace(r"([.!?,])\1+", r"\1", regex=True)                # !!!!  -> !
    s = s.str.replace(r"([A-Za-z])\1{2,}", r"\1\1", regex=True)         # soooo -> soo
    s = s.str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
    return s


def clean_text_chunked(s, chunk=100_000):
    """clean_text() in chunks so 1M+ reviews fit in small-RAM machines"""
    parts = [clean_text(s.iloc[i:i + chunk]) for i in range(0, len(s), chunk)]
    return pd.concat(parts)


def clean_reviews_text(r):
    section("STEP 7: REVIEW TEXT CLEANING")
    sample_idx = r.sample(3, random_state=7).index
    sample_before = r.loc[sample_idx, "review_text"].tolist()

    r["review_text_clean"] = clean_text_chunked(r["review_text"])
    del r["review_text"]                                   # free memory early
    r["review_title_clean"] = clean_text_chunked(r["review_title"])
    del r["review_title"]

    r["review_length"] = r["review_text_clean"].str.len()
    empty = r["review_length"] == 0
    log(f"Reviews empty after cleaning: {int(empty.sum())} -> dropped")
    r = r.loc[~empty]
    r["review_word_count"] = r["review_text_clean"].str.count(" ") + 1   # cheap word count (text is already whitespace-normalised)

    log("\nSample BEFORE -> AFTER")
    for idx, b in zip(sample_idx, sample_before):
        log(f"  before: {b[:140]!r}")
        if idx in r.index:
            log(f"  after : {r.loc[idx, 'review_text_clean'][:140]!r}")
    return r


# --------------------------------------------------------------------------- #
# STEP 8 / 9 - Save, compare, validate
# --------------------------------------------------------------------------- #
def save_outputs(p, r, out_dir):
    section("STEP 8: SAVE CLEANED DATASET")
    out_dir.mkdir(parents=True, exist_ok=True)
    pp, rp = out_dir / "products_cleaned.csv", out_dir / "reviews_cleaned.csv"
    p.to_csv(pp, index=False)
    r.to_csv(rp, index=False)
    log(f"saved {pp}  ({pp.stat().st_size / 1e6:.1f} MB, {len(p):,} rows)")
    log(f"saved {rp}  ({rp.stat().st_size / 1e6:.1f} MB, {len(r):,} rows)")
    return pp, rp


def before_after(before, after, out_dir):
    section("STEP 9a: BEFORE vs AFTER")
    t = pd.DataFrame({"before": pd.Series(before), "after": pd.Series(after)})
    t["change"] = t["after"] - t["before"]
    log(t.to_string())
    t.to_csv(out_dir / "before_after_summary.csv")


def validate(p, r, pp, rp):
    section("STEP 9b: VALIDATION CHECKS")
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        log(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    log("Products")
    check("product_id is unique", p["product_id"].is_unique)
    check("no fully duplicate rows", not p.duplicated().any())
    check("rating within 1-5 (or NaN)", p["rating"].dropna().between(1, 5).all())
    check("price_usd > 0 and not null", (p["price_usd"] > 0).all())
    check("sale_price < price wherever present",
          (p["sale_price_usd"].dropna() < p.loc[p["sale_price_usd"].notna(), "price_usd"]).all())
    check("value_price >= price wherever present",
          (p["value_price_usd"].dropna() >= p.loc[p["value_price_usd"].notna(), "price_usd"]).all())
    check("reviews / loves_count >= 0", (p["reviews"] >= 0).all() and (p["loves_count"] >= 0).all())
    check("no missing in category columns", not p[PRODUCT_CATEGORY_COLS].isna().any().any())
    check("categories have no stray whitespace",
          all((p[c] == p[c].str.strip()).all() for c in PRODUCT_CATEGORY_COLS))
    check("ingredients are clean text (no brackets / quotes / html tags)",
          not p["ingredients_clean"].str.contains(r'[\[\]"]|&quot;|br>', regex=True).any())
    check("ingredient_count matches ingredients_clean",
          (p["ingredient_count"] == p["ingredients_clean"].map(lambda s: len(s.split(" | ")) if s else 0)).all())

    log("\nReviews")
    check("no fully duplicate rows", not r.duplicated().any())
    check("no duplicate (author, product, date, text)",
          not r.duplicated(["author_id", "product_id", "submission_time", "review_text_clean"]).any())
    check("rating is integer 1-5", r["rating"].isin([1, 2, 3, 4, 5]).all())
    check("price_usd > 0", (r["price_usd"] > 0).all())
    check("helpfulness within 0-1 (or NaN)", r["helpfulness"].dropna().between(0, 1).all())
    check("total_feedback = pos + neg",
          (r["total_feedback_count"] == r["total_pos_feedback_count"] + r["total_neg_feedback_count"]).all())
    check("no future dates", (r["submission_time"] <= pd.Timestamp.today()).all())
    check("review_text_clean never empty", (r["review_text_clean"].str.len() > 0).all())
    check("no HTML / URLs left in text",
          not r["review_text_clean"].str.contains(r"<[^>]+>|https?://|www\.", regex=True).any())
    check("categorical columns lower-case & no nulls",
          all(r[c].notna().all() and (r[c] == r[c].str.lower()).all() for c in REVIEW_CATEGORY_COLS))
    check("eye_color has no 'grey' variant", "grey" not in set(r["eye_color"]))
    check("every review maps to a product", r["product_id"].isin(p["product_id"]).all())

    log("\nFiles")
    p_back = pd.read_csv(pp, usecols=["product_id"])
    r_back = pd.read_csv(rp, usecols=["author_id"], dtype=str)
    check("products_cleaned.csv row count matches", len(p_back) == len(p))
    check("reviews_cleaned.csv row count matches", len(r_back) == len(r))

    passed = sum(ok for _, ok in results)
    log(f"\n{passed}/{len(results)} checks passed")
    return passed == len(results)


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Clean Sephora products + reviews dataset")
    ap.add_argument("--zip", default="archive.zip", help="path to archive.zip")
    ap.add_argument("--out", default="cleaned_output", help="output folder")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. load
    products, reviews = load_data(args.zip)
    before = {**snapshot_products(products), **snapshot_reviews(reviews, "review_text")}

    # 2. missing
    products = handle_missing_products(products)
    reviews = handle_missing_reviews(reviews)

    # 3. duplicates
    products = remove_duplicates_products(products)
    reviews = remove_duplicates_reviews(reviews)

    # 4. incorrect ratings / prices
    products = fix_invalid_products(products)
    reviews = fix_invalid_reviews(reviews, set(products["product_id"]))

    # 5. outliers (IQR) - flag only
    products = flag_outliers(products, ["price_usd", "loves_count", "reviews", "rating"],
                             "STEP 5a: OUTLIERS (IQR) - PRODUCTS")
    reviews = flag_outliers(reviews, ["price_usd", "total_feedback_count"],
                            "STEP 5b: OUTLIERS (IQR) - REVIEWS")

    # 6. standardize
    products = standardize_products(products)
    reviews = standardize_reviews(reviews)

    # 7. review text
    reviews = clean_reviews_text(reviews)
    key = ["author_id", "product_id", "submission_time", "review_text_clean"]
    n_dup = int(reviews.duplicated(key).sum())
    reviews = reviews.drop_duplicates(subset=key, keep="first")
    log(f"\nDuplicates that only became visible after text cleaning: {n_dup} -> removed")
    reviews = flag_outliers(reviews, ["review_length"], "STEP 5c: OUTLIERS (IQR) - REVIEW LENGTH")

    # 8. save
    pp, rp = save_outputs(products, reviews, out_dir)

    # 9. before / after + validation
    after = {**snapshot_products(products), **snapshot_reviews(reviews, "review_text_clean")}
    before_after(before, after, out_dir)
    ok = validate(products, reviews, pp, rp)

    (out_dir / "cleaning_report.txt").write_text("\n".join(REPORT_LINES), encoding="utf-8")
    log(f"\nReport saved -> {out_dir / 'cleaning_report.txt'}")
    log("ALL DONE" if ok else "DONE - some checks failed, see above")


if __name__ == "__main__":
    main()
