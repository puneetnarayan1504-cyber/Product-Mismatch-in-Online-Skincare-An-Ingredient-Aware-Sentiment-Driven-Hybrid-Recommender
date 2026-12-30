# Product Mismatch in Online Skincare: An Ingredient-Aware, Sentiment-Driven Hybrid Recommender

An end-to-end data science and business analytics project analyzing **product mismatch in online skincare** using Sephora catalog and customer review data. The project spans data cleaning, exploratory data analysis and feature engineering (**Week 4**), baseline content-based and popularity recommendation models (**Week 5**), and a comprehensive evaluation framework, diagnostic visualizations, and executive `.docx` report (**Week 6**).

> **Non-Clinical Disclaimer:** All models, ingredient keyword flags, and recommendations are decision-support analytics built on public e-commerce data. They do **not** provide dermatological advice or clinical efficacy claims. User-specified ingredient exclusions (e.g., `fragrance`, `alcohol`) are enforced as deterministic hard filters.

---

## Project Objectives

1. **Quantify product mismatch** — defined as dissatisfied skincare purchases (`rating <= 3` or `is_recommended == 0`).
2. **Build transparent recommendation baselines** — comparing popularity-based ranking, TF-IDF ingredient/content similarity, and a hybrid prototype incorporating skin-type satisfaction history.
3. **Evaluate rigorously without leakage** — combining stratified splits, 5-fold cross-validation, temporal leave-one-out ranking evaluation, and segment fairness audits.
4. **Translate model metrics into business impact** — delivering stakeholder-ready insights, return-cost scenario projections, and a 90-day rollout roadmap for the beauty & wellness industry.

---

## Pipeline & Repository Structure

```text
.
├── data_cleaning.py                       # Raw Sephora dataset cleaning & preprocessing pipeline
├── week4_eda_feature_engineering.py       # Week 4: EDA, QA profiling, feature engineering & charts
├── week5_predictive_modeling.py           # Week 5: Popularity baseline & TF-IDF content recommender
├── week6_evaluation_and_charts.py         # Week 6: Offline evaluation, fairness audit & 300-DPI figures
├── build_week6_report.py                  # Week 6: Automated executive DOCX report generator
├── data/                                  # Input catalog & review CSVs (reviews_0-250.csv gitignored)
├── week4_outputs/                         # EDA tables, QA summary, feature dictionary & 4 charts
├── week5_outputs/                         # Top-100 popularity baseline, sample recs & readiness summary
└── week6_outputs/
    ├── Week6_Model_Evaluation_and_Business_Impact_Report.docx
    ├── evaluation_metrics.json
    └── figures/
        ├── fig1_evaluation_pipeline_flowchart.png
        ├── fig2_roc_pr_curves.png
        ├── fig3_confusion_matrices.png
        ├── fig4_recommender_comparison.png
        ├── fig5_segment_performance_skintype.png
        ├── fig6_feature_importance_mismatch.png
        └── fig7_business_impact_projection.png
```

---

## Dataset Summary

| Component | Count / Scope | Notes |
|---|---:|---|
| Total Sephora Catalog | **8,494 products** | 304 brands, 9 primary categories, `0` duplicate IDs |
| Skincare Subset | **2,420 SKUs** | Mean price **$60.51**, median **$44.00** |
| Week 4 Full Review EDA | **1,094,411 reviews** | 5 CSV files, `100%` `product_id` join rate |
| Week 6 Live Modeling Set | **492,281 reviews** | 4 local CSV files (`reviews_0-250.csv` not present locally) |
| Observed Mismatch Rate | **18.9%** | `rating <= 3` or `is_recommended == 0` |
| TF-IDF Content Features | **49,444 n-grams** | Unigrams + bigrams across name, brand, ingredients, highlights |

---

## Key Evaluation Results (Week 6)

![Six-Stage Model Evaluation & Validation Framework](week6_outputs/figures/fig1_evaluation_pipeline_flowchart.png)

### 1. Supervised Mismatch Prediction (80,000 stratified skincare reviews; 80/20 split)

| Model | ROC-AUC | PR-AUC | F1 (0.50) | Recall | Precision | Accuracy | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pre-Purchase: Logistic Regression | 0.631 | 0.283 | 0.351 | 49.1% | 27.3% | 65.7% | 0.229 |
| Pre-Purchase: Random Forest | **0.637** | **0.298** | **0.358** | 57.3% | 26.0% | 61.0% | **0.225** |
| Pre-Purchase: Gradient Boosting | 0.616 | 0.273 | 0.354 | **57.4%** | 25.6% | 60.4% | 0.234 |
| **Post-Review: Sentiment (TF-IDF + LR)** | **0.951** | **0.854** | **0.756** | **85.5%** | **67.8%** | **89.6%** | **0.081** |

- **5-Fold Cross-Validation** (catalog + user profile only, zero target encoding): ROC-AUC = **`0.5880 ± 0.0045`**.
- **Takeaway:** Coarse pre-purchase metadata alone provides moderate mismatch signal; pairing it with peer skin-type history and automated post-review sentiment monitoring unlocks strong early-warning detection.

### 2. Offline Top-10 Recommender Benchmark (Temporal Leave-One-Out, 1,500 users)

| Recommender System | Hit @ 10 | NDCG @ 10 | Precision @ 10 | Catalog Coverage (SKUs) | Diversity (ILD) | Novelty (bits) |
|---|---:|---:|---:|---:|---:|---:|
| Popularity Baseline (Week 5) | 0.0% | 0.0000 | 0.00% | 0.4% (10) | 0.943 | 7.67 |
| TF-IDF Content-Based (Week 5) | 31.1% | 0.2495 | 3.11% | **84.5%** (2,044) | 0.810 | **13.09** |
| **Hybrid (Content + Skin-Type + Pop)** | **31.7%** | **0.2555** | **3.17%** | 69.6% (1,685) | **0.840** | 12.22 |

![Offline Top-10 Recommender Comparison](week6_outputs/figures/fig4_recommender_comparison.png)

### 3. Segment Fairness & Key Mismatch Drivers

- **Price Band Disparity:** Budget skincare exhibits a **23.6%** mismatch rate vs. **17.9%** (mid) and **17.2%** (premium).
- **Skin-Type Performance:** Combination (`AUC 0.647`) and dry (`AUC 0.620`) outperform oily (`AUC 0.580`) and normal (`AUC 0.575`), pointing to clear ROI from richer onboarding attributes (sensitivity, acne-prone, climate).
- **Top Pre-Purchase Signal:** `skin_type × product` historical mismatch rate accounts for **49.5%** of Random Forest feature importance.
- **Top Review Mismatch Terms:** `unfortunately`, `wanted love`, `disappointed`, `broke`, `return`, `returned`.

---

## Executive Deliverable

Download the complete Week 6 Word report (covering evaluation strategy, business metric translations, ROC/PR & confusion matrices, fairness audit, illustrative financial scenarios, 90-day roadmap, and A/B test blueprint):

- **[Week6_Model_Evaluation_and_Business_Impact_Report.docx](week6_outputs/Week6_Model_Evaluation_and_Business_Impact_Report.docx)**

---

## How to Reproduce

### Prerequisites

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn python-docx pillow
```

### Run the Pipeline

```bash
# 1. Week 4: EDA & Feature Engineering
python week4_eda_feature_engineering.py --data_dir data --output_dir week4_outputs

# 2. Week 5: Baseline Content-Based & Popularity Recommender
python week5_predictive_modeling.py --products data/product_features.csv --output_dir week5_outputs

# 3. Week 6: Model Evaluation, Fairness Audit & Charts
python week6_evaluation_and_charts.py

# 4. Week 6: Build Executive DOCX Report
python build_week6_report.py
```

---

## Future Enhancements

- Restore `reviews_0-250.csv` so top-250 blockbuster SKUs are included in production retraining.
- Add collaborative filtering (matrix factorization / ALS) on full user-product interaction histories.
- Upgrade TF-IDF sentiment to transformer-based **aspect-level sentiment** (hydration, irritation, breakouts, fragrance, texture, value).
- Parse structured INCI lists with concentration/allergen ontologies and run a controlled 3-arm online A/B test.
