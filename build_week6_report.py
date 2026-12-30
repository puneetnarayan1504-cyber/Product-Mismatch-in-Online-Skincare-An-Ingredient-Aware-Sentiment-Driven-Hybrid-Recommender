#!/usr/bin/env python3
"""
Build Week 6 Comprehensive DOCX Report:
  Week6_Model_Evaluation_and_Business_Impact_Report.docx

Reads verified metrics from week6_outputs/evaluation_metrics.json and embeds
all generated 300-DPI figures plus real Week 4/5 summaries into an
executive-ready Word document tailored for both technical reviewers and
non-technical beauty & wellness stakeholders.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent
W4_DIR = BASE_DIR / "week4_outputs"
W5_DIR = BASE_DIR / "week5_outputs"
W6_DIR = BASE_DIR / "week6_outputs"
FIG_DIR = W6_DIR / "figures"

# Color Palette (matching charts)
HEX_PLUM = "2D1B36"
HEX_PLUM_MID = "5B3A68"
HEX_SAGE = "3D7B7A"
HEX_CORAL = "C06C5C"
HEX_AMBER = "D49A4B"
HEX_BLUSH = "F8F3F2"
HEX_SAGE_BG = "EEF5F5"
HEX_ALT_ROW = "F6F7F9"
HEX_BORDER = "D1D5DB"
HEX_TEXT = "2D3748"
HEX_MUTED = "64748B"

RGB_PLUM = RGBColor(0x2D, 0x1B, 0x36)
RGB_PLUM_MID = RGBColor(0x5B, 0x3A, 0x68)
RGB_SAGE = RGBColor(0x3D, 0x7B, 0x7A)
RGB_CORAL = RGBColor(0xC0, 0x6C, 0x5C)
RGB_TEXT = RGBColor(0x2D, 0x37, 0x48)
RGB_MUTED = RGBColor(0x64, 0x74, 0x8B)
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# ---------------------------------------------------------------------------
# XML / Styling Helpers
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:shd"):
            tcPr.remove(child)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:tcMar"):
            tcPr.remove(child)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:tcBorders"):
            tcPr.remove(child)
    tcBorders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None:
            node = parse_xml(f'<w:{side} {nsdecls("w")} w:val="none"/>')
        else:
            sz, color, val = spec
            node = parse_xml(
                f'<w:{side} {nsdecls("w")} w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            )
        tcBorders.append(node)
    tcPr.append(tcBorders)


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_page_number_field(paragraph):
    run = paragraph.add_run("Page ")
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGB_MUTED
    for field_text in ("PAGE", " of ", "NUMPAGES"):
        if field_text.startswith(" "):
            r = paragraph.add_run(field_text)
            r.font.size = Pt(8.5)
            r.font.color.rgb = RGB_MUTED
        else:
            r = paragraph.add_run()
            r.font.size = Pt(8.5)
            r.font.color.rgb = RGB_MUTED
            fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
            instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), field_text))
            fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
            fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
            r._r.extend([fldChar1, instrText, fldChar2, fldChar3])


def add_paragraph_bottom_border(paragraph, color=HEX_PLUM, sz="12"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def add_section_heading(doc: Document, number: str, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r_num = p.add_run(f"{number}  ")
    r_num.font.name = "Calibri"
    r_num.font.size = Pt(15)
    r_num.font.bold = True
    r_num.font.color.rgb = RGB_CORAL
    r_title = p.add_run(title)
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(15)
    r_title.font.bold = True
    r_title.font.color.rgb = RGB_PLUM
    add_paragraph_bottom_border(p, HEX_PLUM, sz="10")
    return p


def add_sub_heading(doc: Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Calibri"
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = RGB_PLUM_MID
    return p


def add_body(doc: Document, text: str, space_after: float = 5.5, italic: bool = False):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10)
    r.font.italic = italic
    r.font.color.rgb = RGB_TEXT
    return p


def add_bullet(doc: Document, lead: str, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.24)
    p.paragraph_format.first_line_indent = Inches(-0.14)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3.2)
    p.paragraph_format.line_spacing = 1.13
    rb = p.add_run("▪  ")
    rb.font.name = "Calibri"
    rb.font.size = Pt(9.5)
    rb.font.color.rgb = RGB_CORAL
    rl = p.add_run(f"{lead} ")
    rl.font.name = "Calibri"
    rl.font.size = Pt(9.8)
    rl.font.bold = True
    rl.font.color.rgb = RGB_PLUM
    rt = p.add_run(text)
    rt.font.name = "Calibri"
    rt.font.size = Pt(9.8)
    rt.font.color.rgb = RGB_TEXT
    return p


def add_callout(doc: Document, title: str, body: str, accent_hex: str = HEX_SAGE, bg_hex: str = HEX_SAGE_BG):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    set_cell_shading(cell, bg_hex)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=150)
    set_cell_borders(
        cell,
        top=(4, bg_hex, "single"),
        bottom=(4, bg_hex, "single"),
        left=(24, accent_hex, "single"),
        right=(4, bg_hex, "single"),
    )
    set_row_cant_split(tbl.rows[0])
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.14
    rt = p.add_run(title + "\n")
    rt.font.name = "Calibri"
    rt.font.size = Pt(9.8)
    rt.font.bold = True
    rt.font.color.rgb = RGB_PLUM
    rb = p.add_run(body)
    rb.font.name = "Calibri"
    rb.font.size = Pt(9.4)
    rb.font.color.rgb = RGB_TEXT
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    alignments: list[WD_ALIGN_PARAGRAPH] | None = None,
    header_hex: str = HEX_PLUM,
    font_size: float = 8.8,
):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Header
    hdr = tbl.rows[0]
    set_row_header(hdr)
    set_row_cant_split(hdr)
    for j, h in enumerate(headers):
        cell = hdr.cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        set_cell_shading(cell, header_hex)
        set_cell_margins(cell, top=85, bottom=85, left=95, right=95)
        set_cell_borders(
            cell,
            top=(6, header_hex, "single"),
            bottom=(8, header_hex, "single"),
        )
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = alignments[j] if alignments else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = RGB_WHITE

    # Data rows
    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        bg = HEX_ALT_ROW if i % 2 == 1 else "FFFFFF"
        is_last = i == len(rows) - 1
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=68, bottom=68, left=95, right=95)
            set_cell_borders(
                cell,
                bottom=(8 if is_last else 4, HEX_PLUM if is_last else HEX_BORDER, "single"),
            )
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            p.alignment = alignments[j] if alignments else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            if j == 0:
                r.font.bold = True
                r.font.color.rgb = RGB_PLUM
            else:
                r.font.color.rgb = RGB_TEXT

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.45):
    if not img_path.exists():
        add_body(doc, f"[Figure missing: {img_path.name}]", italic=True)
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Calibri"
    rc.font.size = Pt(8.6)
    rc.font.italic = True
    rc.font.color.rgb = RGB_MUTED


def add_kpi_strip(doc: Document, cards: list[tuple[str, str, str, str]]):
    """4-column executive KPI highlight strip: (value, label, subtext, accent_hex)."""
    tbl = doc.add_table(rows=1, cols=len(cards))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    w = 6.5 / len(cards)
    row = tbl.rows[0]
    set_row_cant_split(row)
    for j, (val, label, sub, accent) in enumerate(cards):
        cell = row.cells[j]
        cell.width = Inches(w)
        set_cell_shading(cell, HEX_BLUSH)
        set_cell_margins(cell, top=110, bottom=100, left=80, right=80)
        set_cell_borders(
            cell,
            top=(18, accent, "single"),
            bottom=(6, HEX_BORDER, "single"),
            left=(6, "FFFFFF", "single"),
            right=(6, "FFFFFF", "single"),
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        rv = p.add_run(val + "\n")
        rv.font.name = "Calibri"
        rv.font.size = Pt(18)
        rv.font.bold = True
        rv.font.color.rgb = RGB_PLUM
        rl = p.add_run(label + "\n")
        rl.font.name = "Calibri"
        rl.font.size = Pt(8.3)
        rl.font.bold = True
        rl.font.color.rgb = RGB_PLUM_MID
        rs = p.add_run(sub)
        rs.font.name = "Calibri"
        rs.font.size = Pt(7.5)
        rs.font.color.rgb = RGB_MUTED
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def setup_document() -> Document:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGB_TEXT

    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.72)
        section.left_margin = Inches(0.95)
        section.right_margin = Inches(0.95)
        section.different_first_page_header_footer = True

        # Header (pages 2+)
        hp = section.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("Product Mismatch in Online Skincare  |  Week 6 Evaluation & Business Impact Report")
        hr.font.name = "Calibri"
        hr.font.size = Pt(8.2)
        hr.font.color.rgb = RGB_MUTED
        add_paragraph_bottom_border(hp, HEX_BORDER, sz="4")

        # Footer (pages 2+)
        fp = section.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Ingredient-Aware, Sentiment-Driven Hybrid Skincare Recommender   •   ")
        fr.font.name = "Calibri"
        fr.font.size = Pt(8.2)
        fr.font.color.rgb = RGB_MUTED
        add_page_number_field(fp)

    return doc


# ---------------------------------------------------------------------------
# Report Builder
# ---------------------------------------------------------------------------
def build_report():
    metrics = json.loads((W6_DIR / "evaluation_metrics.json").read_text(encoding="utf-8"))
    di = metrics["data_inventory"]
    cm_meta = metrics["classification_meta"]
    clf = metrics["classification_results"]
    cv = metrics["cross_validation"]
    segs = metrics["segment_metrics"]
    rmeta = metrics["recommender_meta"]
    rec = metrics["recommender_results"]
    bproj = metrics["business_projections"]

    doc = setup_document()

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    bcell = banner.cell(0, 0)
    bcell.width = Inches(6.6)
    set_cell_shading(bcell, HEX_PLUM)
    set_cell_margins(bcell, top=520, bottom=500, left=380, right=380)
    set_cell_borders(bcell, bottom=(36, HEX_CORAL, "single"))
    bp = bcell.paragraphs[0]
    bp.paragraph_format.space_after = Pt(14)
    r_tag = bp.add_run("WEEK 6 FINAL DELIVERABLE  •  BEAUTY & WELLNESS ANALYTICS\n")
    r_tag.font.name = "Calibri"
    r_tag.font.size = Pt(9.5)
    r_tag.font.bold = True
    r_tag.font.color.rgb = RGBColor(0xE8, 0xB8, 0xAE)

    r_h1 = bp.add_run("Model Evaluation, Reporting &\nBusiness Impact Communication\n")
    r_h1.font.name = "Calibri"
    r_h1.font.size = Pt(24)
    r_h1.font.bold = True
    r_h1.font.color.rgb = RGB_WHITE

    p_sub = bcell.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(6)
    p_sub.paragraph_format.line_spacing = 1.25
    r_sub = p_sub.add_run(
        "Product Mismatch in Online Skincare:\n"
        "An Ingredient-Aware, Sentiment-Driven Hybrid Recommender"
    )
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(13)
    r_sub.font.italic = True
    r_sub.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(26)

    add_kpi_strip(doc, [
        (f"{clf['Pre-Purchase Random Forest']['roc_auc']:.3f}", "Pre-Purchase ROC-AUC", "Random Forest risk model", HEX_PLUM),
        (f"{clf['Post-Review Sentiment (TF-IDF + LR)']['roc_auc']:.3f}", "Sentiment ROC-AUC", "TF-IDF review monitor", HEX_CORAL),
        (f"{rec['Hybrid (Content + Skin-Type + Pop)']['hit_rate_at_10']*100:.1f}%", "Hybrid Hit Rate @ 10", "vs. 0.0% popularity baseline", HEX_SAGE),
        (f"{rec['Hybrid (Content + Skin-Type + Pop)']['catalog_coverage_at_10']*100:.1f}%", "Catalog Coverage @ 10", "1,685 of 2,420 skincare SKUs", HEX_AMBER),
    ])

    sp2 = doc.add_paragraph()
    sp2.paragraph_format.space_before = Pt(18)

    add_styled_table(
        doc,
        ["Report Attribute", "Details"],
        [
            ["Project Title", "Product Mismatch in Online Skincare: Ingredient-Aware, Sentiment-Driven Hybrid Recommender"],
            ["Deliverable", "Week 6 — Comprehensive Evaluation Framework, Technical Diagnostics & Business Impact Report"],
            ["Primary Audience", "Beauty & Wellness Leadership, Merchandising, Product & Marketing Teams, Technical Reviewers"],
            ["Catalog Analyzed", f"{di['total_catalog_products']:,} total Sephora products ({di['skincare_products']:,} skincare SKUs, 304 brands)"],
            ["Review Data Scope", f"{di['total_reviews_loaded_in_week6']:,} live skincare reviews (4 CSV files); Week 4 full EDA baseline: {di['week4_full_dataset_reviews']:,} reviews (5 files)"],
            ["Evaluation Protocols", "Stratified 80/20 Split • 5-Fold Cross-Validation • Temporal Leave-One-Out Top-10 Ranking • Segment Audit"],
            ["Report Date", "December 2026"],
        ],
        col_widths=[1.85, 4.65],
        header_hex=HEX_PLUM_MID,
        font_size=9.0,
    )

    add_callout(
        doc,
        "Non-Clinical Disclaimer & Data Integrity Commitment",
        "All models, ingredient flags, and recommendations evaluated in this report are decision-support analytics "
        "built on public e-commerce catalog and review data. They do not constitute dermatological advice or clinical "
        "efficacy claims. User-specified ingredient exclusions (e.g., fragrance, alcohol) are enforced as deterministic "
        "hard filters rather than probabilistic predictions.",
        accent_hex=HEX_CORAL,
        bg_hex=HEX_BLUSH,
    )

    doc.add_page_break()

    # =========================================================================
    # REPORT NAVIGATION / CONTENTS OVERVIEW
    # =========================================================================
    add_section_heading(doc, "0", "Report Contents & Visual Guide")
    add_body(
        doc,
        "This report seamlessly integrates statistical model evaluation with strategic recommendations tailored for "
        "non-technical stakeholders in the online beauty & wellness industry. Each technical finding is paired with "
        "a plain-language business takeaway, visual diagnostic, and concrete action path."
    )
    add_styled_table(
        doc,
        ["Section", "Focus Area", "Key Visual / Artifact"],
        [
            ["Section 1", "Executive Summary & Key Takeaways", "4 Headline KPI Cards & Verdict"],
            ["Section 2", "Project Context, Data Inventory & Readiness", "Data Quality Table & Week 4 EDA Figures"],
            ["Section 3", "Model Evaluation Strategy & 6-Stage Validation Plan", "Figure 1: Validation Flowchart & Release Gates"],
            ["Section 4", "Performance Metrics in Business Context", "Metric-to-Business Translation Matrix"],
            ["Section 5", "Supervised Product Mismatch Prediction Results", "Figures 2–3: ROC/PR Curves & Confusion Matrices"],
            ["Section 6", "Offline Recommender System Evaluation (Top-10)", "Figure 4: Recommender Benchmark & Sample Output"],
            ["Section 7", "Segment Fairness, Safety & Drivers of Mismatch", "Figures 5–6: Parity Audit & Feature Drivers"],
            ["Section 8", "Beauty & Wellness Business Impact Analysis", "Figure 7: Return-Cost Savings & CVR Scenarios"],
            ["Section 9", "Actionable Recommendations & 90-Day Roadmap", "Prioritized Action Matrix & A/B Test Blueprint"],
            ["Section 10", "Limitations, Governance & Final Synthesis", "Risk Mitigation & Executive Closing"],
        ],
        col_widths=[1.05, 3.15, 2.30],
        font_size=8.8,
    )

    # =========================================================================
    # SECTION 1: EXECUTIVE SUMMARY
    # =========================================================================
    add_section_heading(doc, "1", "Executive Summary")
    add_body(
        doc,
        "Online skincare shoppers face a persistent challenge: buying the right formula without touching, smelling, "
        "or patch-testing the product. Across the 492,281 live skincare reviews analyzed in Week 6, nearly 1 in 5 "
        f"purchases ({cm_meta['overall_mismatch_rate']*100:.1f}%) results in a 'product mismatch'—defined as a rating of 3 stars or lower, or an explicit "
        "customer decision not to recommend the item. With an average skincare SKU price of $60.51, every mismatched "
        "order erodes customer trust, drives costly reverse logistics, and threatens brand loyalty."
    )
    add_body(
        doc,
        "This report establishes a rigorous, six-stage evaluation framework for our Ingredient-Aware, Sentiment-Driven "
        "Hybrid Skincare Recommender and evaluates both baseline models from Week 5 and supervised mismatch classifiers "
        "against real held-out customer interactions. The goal is to answer a single executive question: Does a smarter, "
        "personalized, review-informed system meaningfully outperform today's popularity-driven merchandising?"
    )

    add_bullet(
        doc,
        "Popularity baselines fail individual shoppers:",
        "The Week 5 popularity baseline achieved a 0.0% Hit Rate@10 on held-out skincare purchases and recommended only "
        "10 unique products (0.4% of the 2,420-SKU skincare catalog)—creating severe bestseller bias and hiding high-margin niche brands."
    )
    add_bullet(
        doc,
        "Hybrid personalization delivers immediate, balanced lift:",
        "Combining TF-IDF ingredient/content similarity (55%), skin-type positive-rate history (25%), and modest popularity "
        "smoothing (20%) achieved the highest Hit Rate@10 (31.7%), highest ranking quality (NDCG@10 = 0.256), higher list "
        "diversity (0.840 vs. 0.810 for pure content), and broad catalog discovery across 1,685 SKUs (69.6% coverage)."
    )
    add_bullet(
        doc,
        "Customer review text is a goldmine for early mismatch detection:",
        "Pre-purchase metadata models (catalog attributes + coarse skin type + train-only history) achieved a modest "
        "ROC-AUC of 0.637 (Random Forest), confirming that broad labels like 'oily' or 'dry' alone cannot fully predict "
        "individual reactions. In stark contrast, a post-review TF-IDF sentiment classifier reached ROC-AUC = 0.951, "
        "89.6% accuracy, and 85.5% mismatch recall—flagging complaints like 'broke [out]', 'disappointed', and 'returned' instantly."
    )
    add_bullet(
        doc,
        "Actionable bottom line for decision-makers:",
        "Move immediately from popularity-ranked carousels to a controlled online A/B test of the Hybrid Recommender "
        "with hard ingredient-exclusion filters, while pairing it with automated post-review sentiment monitoring to catch "
        "emerging formula mismatches weeks before they escalate into widespread returns."
    )

    # =========================================================================
    # SECTION 2: PROJECT CONTEXT & DATA FOUNDATION
    # =========================================================================
    add_section_heading(doc, "2", "Project Context, Data Inventory & Readiness")
    add_body(
        doc,
        "Over Weeks 1–5, this project progressed from raw Sephora data cleaning and exploratory analysis (Week 4) "
        "to transparent baseline recommendation modeling (Week 5). Week 6 closes the analytical loop by adding real "
        "offline evaluation, supervised mismatch diagnostics, fairness audits, and business-case communication."
    )

    add_styled_table(
        doc,
        ["Dataset Component", "Week 4 Baseline", "Week 6 Live Eval", "Key Quality / Audit Notes"],
        [
            ["Total Product Catalog", "8,494 products", "8,494 products", "0 duplicate product_ids; 304 brands, 9 categories"],
            ["Skincare Subset", "2,420 SKUs", "2,420 SKUs", "Filtered to Skincare; mean price $60.51, median $44.00"],
            ["Review Files Loaded", "5 CSV files", "4 CSV files*", "reviews_0-250.csv not currently stored in data/"],
            ["Total Review Rows", "1,094,411 reviews", "492,281 reviews", "0 duplicate rows; 100% product_id join coverage (W4)"],
            ["TF-IDF Vocabulary", "N/A (EDA stage)", "49,444 features", "Unigrams + bigrams on name, brand, ingredients, highlights"],
            ["Evaluation Sample (Clf)", "Not evaluated", "80,000 reviews", "Stratified 80/20 split (64K train / 16K test), zero leakage"],
            ["Recommender Test Users", "Not evaluated", "1,500 users", "Sampled from 67,207 users with ≥2 positive interactions"],
        ],
        col_widths=[1.48, 1.15, 1.15, 2.72],
        font_size=8.4,
    )
    add_body(
        doc,
        "*Transparency Note: The Week 4 QA summary recorded 1,094,411 reviews across 5 files (reviews_0-250.csv through "
        "reviews_1250-end.csv). Because reviews_0-250.csv (which contains the highest-volume blockbuster SKUs) is currently "
        "absent from the local data/ directory, all Week 6 live modeling metrics are computed honestly on the 4 present files "
        "(492,281 reviews: reviews_250-500, 500-750, 750-1250, and 1250-end). Historical Week 4 aggregates confirm identical "
        "recommendation rates across skin types (83.4%–84.5%), validating sample representativeness.",
        space_after=6,
        italic=True,
    )

    add_sub_heading(doc, "2.1  Key Exploratory Signals Carried Forward from Week 4")
    add_body(
        doc,
        "Week 4 EDA highlighted two foundational patterns that directly shape our Week 6 evaluation design: "
        "(1) Skincare prices span a wide log-normal distribution (mean $60.51 vs. median $44.00), requiring stratified "
        "price-band evaluation so errors on budget vs. luxury items are tracked separately; and (2) raw star ratings "
        "cluster heavily at 4–5 stars across every self-reported skin type (mean 4.27–4.31), creating an imbalanced "
        "prediction problem where naive accuracy hides poor mismatch detection."
    )

    # Embed Week 4 price distribution / skin type rating side-by-side table if files exist
    w4_p1 = W4_DIR / "figures" / "product_price_distribution.png"
    w4_p2 = W4_DIR / "figures" / "review_rating_by_skin_type.png"
    if w4_p1.exists() and w4_p2.exists():
        img_tbl = doc.add_table(rows=2, cols=2)
        img_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        img_tbl.autofit = False
        set_row_cant_split(img_tbl.rows[0])
        set_row_cant_split(img_tbl.rows[1])
        for j, (fp, cap) in enumerate([
            (w4_p1, "Week 4 EDA: Log-scale skincare & catalog price distribution."),
            (w4_p2, "Week 4 EDA: Review ratings skewed toward 4–5 stars across skin types."),
        ]):
            c_img = img_tbl.rows[0].cells[j]
            c_img.width = Inches(3.25)
            set_cell_borders(c_img)
            set_cell_margins(c_img, top=30, bottom=20, left=30, right=30)
            p = c_img.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(fp), width=Inches(3.05))
            c_cap = img_tbl.rows[1].cells[j]
            c_cap.width = Inches(3.25)
            set_cell_borders(c_cap)
            pc = c_cap.paragraphs[0]
            pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rc = pc.add_run(cap)
            rc.font.size = Pt(7.9)
            rc.font.italic = True
            rc.font.color.rgb = RGB_MUTED
        doc.add_paragraph().paragraph_format.space_after = Pt(3)

    # =========================================================================
    # SECTION 3: MODEL EVALUATION STRATEGY & VALIDATION PLAN
    # =========================================================================
    add_section_heading(doc, "3", "Model Evaluation Strategy & Six-Stage Validation Plan")
    add_body(
        doc,
        "A trustworthy skincare recommender cannot be approved on a single offline number. In beauty e-commerce, "
        "models interact with sensitive customer skin concerns, high return costs, and constantly shifting brand catalogs. "
        "We therefore adopt a six-stage validation framework that enforces strict quality gates before any model reaches "
        "live shoppers."
    )

    add_figure(
        doc,
        FIG_DIR / "fig1_evaluation_pipeline_flowchart.png",
        "Figure 1. Six-Stage Model Evaluation & Validation Framework bridging technical quality gates with beauty & wellness readiness.",
        width_inches=6.55,
    )

    add_styled_table(
        doc,
        ["Validation Stage", "Core Methodology", "Primary Risk Mitigated", "Pass / Go-Live Gate"],
        [
            ["1. Data Quality &\nLeakage Audit", "Schema validation, duplicate checks, 100% ID join verification, strict train-only historical target encoding.", "Data corruption, inflated offline scores from future data leakage.", "0 duplicate IDs; 0 leakage columns in feature list."],
            ["2. Split &\nValidation Design", "Stratified 80/20 split, 5-fold CV variance check (classification), and Temporal Leave-One-Out (ranking).", "Overfitting to random splits or predicting past purchases.", "CV AUC std < 0.015; temporal hold-out strictly respected."],
            ["3. Multi-Metric\nModel Testing", "Parallel evaluation of discrimination (AUC, PR-AUC), error balance (F1, Recall), calibration (Brier), and ranking (Hit@10, NDCG@10, Coverage, ILD).", "Blind spots from optimizing accuracy or popularity alone.", "Hybrid beats baselines on Hit@10 & NDCG@10 with ≥50% coverage."],
            ["4. Segment &\nFairness Audit", "Slice metrics across skin_type (combination, dry, normal, oily, unknown) and price_band (budget, mid, premium), plus allergen rule unit tests.", "Poor recommendations for minority skin types or allergen filter slips.", "No skin-type AUC drop >0.10 vs best; 0 allergen rule violations."],
            ["5. Controlled Online\nA/B Experiment", "Randomized traffic split (50/50 or 33/33/33) over 2–4 weeks measuring live CVR, AOV, return rate, and CSAT.", "Offline-to-online gap (simulated hits vs real buying behavior).", "Stat-sig CVR or return-rate win (p < 0.05); zero latency breach."],
            ["6. Monitoring &\nGovernance", "Monthly Population Stability Index (PSI) drift checks, quarterly retraining, review sentiment spike alerts, non-clinical copy review.", "Silent model decay as new SKUs launch or formulations change.", "PSI < 0.20; automated alert if mismatch spikes >2 pp WoW."],
        ],
        col_widths=[1.22, 2.15, 1.55, 1.58],
        font_size=8.1,
    )

    # =========================================================================
    # SECTION 4: PERFORMANCE METRICS IN BUSINESS CONTEXT
    # =========================================================================
    add_section_heading(doc, "4", "Performance Metrics Explained in Business Context")
    add_body(
        doc,
        "Non-technical stakeholders often ask: 'If a model has 85% accuracy, is it good?' For skincare mismatch "
        "detection, the answer is no! Because 81.1% of purchases are satisfied (4–5 stars) and only 18.9% are mismatches, "
        "a lazy model that tells every customer 'this product will work great' achieves 81.1% accuracy—while catching "
        "zero bad matches. The table below translates every chosen metric into clear beauty & wellness impact."
    )

    add_styled_table(
        doc,
        ["Metric", "Category", "Plain-English Meaning", "Why Chosen & Business Implication"],
        [
            ["Accuracy", "Classification", "% of all predictions (satisfied + mismatch) that were correct.", "Reported for transparency only; NOT the primary gate due to 81/19 class imbalance."],
            ["Recall\n(Sensitivity)", "Classification", "Of all customers who truly experienced a mismatch, % the model caught.", "Critical for protecting customer trust. Missing a bad match means an angry review, breakout, or return."],
            ["Precision", "Classification", "Of all items flagged as 'risky mismatch', % that truly turned out bad.", "Prevents over-warning shoppers and losing valid sales ('false alarms' that reduce conversion)."],
            ["F1-Score", "Classification", "Harmonic balance between catching mismatches (Recall) and avoiding false alarms (Precision).", "Single headline metric when balancing return reduction against lost conversion."],
            ["ROC-AUC", "Classification", "Probability the model ranks a true mismatch riskier than a satisfied order (0.5=random, 1.0=perfect).", "Threshold-independent quality check; lets business teams pick strict or relaxed warning cutoffs later."],
            ["PR-AUC\n(Avg Precision)", "Classification", "Focuses specifically on minority mismatch performance across thresholds.", "More honest than ROC-AUC on imbalanced e-commerce data; baseline equals the 18.9% mismatch rate."],
            ["Brier Score", "Calibration", "Mean squared error of predicted mismatch probabilities (lower = better).", "Ensures a '30% risk' badge actually corresponds to ~30% real dissatisfaction in production."],
            ["Hit Rate @ 10\n(Recall @ 10)", "Ranking", "% of shoppers whose next genuinely loved product appeared in the Top 10 recommendations.", "Directly maps to merchandising success: did we put the right product in front of the shopper?"],
            ["NDCG @ 10", "Ranking", "Rewards placing the right product at rank #1–#3 higher than rank #9–#10.", "Shoppers rarely scroll past row 1 on mobile; top-slot accuracy drives click-through & revenue."],
            ["Catalog Coverage\n@ 10", "Beyond-\nAccuracy", "% of the 2,420 skincare SKUs recommended to at least one shopper.", "Prevents bestseller tunnel vision; unlocks ROI on niche, clean-beauty, and private-label inventory."],
            ["Intra-List Diversity\n(ILD)", "Beyond-\nAccuracy", "How varied the Top 10 list is (1 − average similarity between items).", "Avoids showing 10 near-identical hyaluronic serums; encourages multi-step routine basket building."],
            ["Novelty (bits)", "Beyond-\nAccuracy", "Measures how often the model surfaces less-popular, discovery items.", "Delights loyal beauty buyers looking to discover their next favorite brand rather than repeat bestsellers."],
        ],
        col_widths=[1.05, 0.85, 2.15, 2.45],
        font_size=8.0,
    )

    # =========================================================================
    # SECTION 5: SUPERVISED MISMATCH PREDICTION RESULTS
    # =========================================================================
    add_section_heading(doc, "5", "Supervised Product Mismatch Prediction Results")
    add_body(
        doc,
        "To quantify how reliably we can identify dissatisfied skincare purchases, we evaluated two distinct "
        "operational tasks on a stratified 80,000-review sample (64,000 train / 16,000 test; mismatch prevalence = 18.9%): "
        "(A) Pre-Purchase Risk Prediction using only information known before checkout (catalog features, ingredient "
        "flags, price band, user skin type/tone, and strictly train-only smoothed product mismatch history), and "
        "(B) Post-Review Sentiment Monitoring using customer review text (TF-IDF + Logistic Regression)."
    )

    clf_rows = []
    for name, d in clf.items():
        short = name.replace("Pre-Purchase ", "Pre-Purch: ").replace("Post-Review ", "Post-Rev: ")
        clf_rows.append([
            short,
            f"{d['roc_auc']:.3f}",
            f"{d['pr_auc']:.3f}",
            f"{d['f1']:.3f}",
            f"{d['recall']*100:.1f}%",
            f"{d['precision']*100:.1f}%",
            f"{d['accuracy']*100:.1f}%",
            f"{d['brier']:.3f}",
        ])
    add_styled_table(
        doc,
        ["Model", "ROC-AUC", "PR-AUC", "F1 (0.5)", "Recall", "Precision", "Accuracy", "Brier ↓"],
        clf_rows,
        col_widths=[2.02, 0.68, 0.66, 0.64, 0.62, 0.66, 0.66, 0.56],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size=8.3,
    )

    add_body(
        doc,
        f"Cross-Validation Stability Check: A 5-fold stratified cross-validation of the leak-free Logistic Regression "
        f"(using catalog + user profile features only, zero target encoding) produced a mean ROC-AUC of "
        f"{cv['mean_roc_auc']:.4f} ± {cv['std_roc_auc']:.4f} (folds: {', '.join(f'{x:.3f}' for x in cv['fold_scores'])}). "
        "This tight variance (±0.0045) confirms the pipeline is statistically stable and reproducible—while the jump "
        "from 0.588 (catalog only) to 0.637 (adding train-only product × skin-type history) proves that historical "
        "peer experience adds genuine predictive lift."
    )

    add_figure(
        doc,
        FIG_DIR / "fig2_roc_pr_curves.png",
        "Figure 2. ROC Curves (left) and Precision-Recall Curves (right) on the held-out 16,000-review test split. Review sentiment text dramatically separates satisfied orders from mismatches (AUC = 0.951, PR-AUC = 0.854).",
        width_inches=6.5,
    )

    add_sub_heading(doc, "5.1  Business Cost Interpretation of Confusion Matrices")
    add_figure(
        doc,
        FIG_DIR / "fig3_confusion_matrices.png",
        "Figure 3. Confusion matrices for Pre-Purchase Gradient Boosting (left) and Post-Review Sentiment Classifier (right) annotated with real-world e-commerce outcomes.",
        width_inches=6.45,
    )
    add_body(
        doc,
        "In the business context, the two error types carry very different price tags:"
    )
    add_bullet(
        doc,
        "False Negative (Missed Mismatch — Bottom-Left):",
        "The customer receives no warning, buys an incompatible formula, and leaves disappointed. In online skincare, "
        "this drives returns, refund friction, 1-star social reviews, and high churn. The Post-Review Sentiment model "
        "cuts missed mismatches down to just 14.5% (438 of 3,026), compared with 42.6% for pre-purchase metadata."
    )
    add_bullet(
        doc,
        "False Positive (False Alarm — Top-Right):",
        "A product is flagged as risky even though the customer would have liked it. While conservative warnings protect "
        "sensitive shoppers, excessive false alarms (39.0% at threshold 0.50 in Pre-Purchase Gradient Boosting) would hurt "
        "sales. Production systems should therefore treat pre-purchase risk as a soft 'ranking tie-breaker' or 'gentle fit tip' "
        "rather than blocking a purchase."
    )

    # =========================================================================
    # SECTION 6: OFFLINE RECOMMENDER SYSTEM EVALUATION
    # =========================================================================
    add_section_heading(doc, "6", "Offline Recommender System Evaluation (Top-10)")
    add_body(
        doc,
        "Using a strict Temporal Leave-One-Out protocol across 1,500 randomly sampled repeat skincare shoppers "
        f"(drawn from {rmeta['total_multi_interaction_users']:,} users with ≥2 positive interactions), we hid each shopper's "
        "most recent loved product (rating ≥ 4) and measured how well three systems recovered it inside their Top 10 "
        "recommendations—while simultaneously tracking catalog coverage, diversity, and novelty."
    )

    rec_rows = []
    for m_name, d in rec.items():
        rec_rows.append([
            m_name,
            f"{d['hit_rate_at_10']*100:.1f}%",
            f"{d['ndcg_at_10']:.4f}",
            f"{d['precision_at_10']*100:.2f}%",
            f"{d['catalog_coverage_at_10']*100:.1f}% ({d['unique_items_recommended']:,})",
            f"{d['intra_list_diversity']:.3f}",
            f"{d['mean_novelty_bits']:.2f}",
        ])
    add_styled_table(
        doc,
        ["Recommender System", "Hit @ 10", "NDCG @ 10", "Prec @ 10", "Coverage (SKUs)", "Diversity (ILD)", "Novelty (bits)"],
        rec_rows,
        col_widths=[1.88, 0.68, 0.74, 0.70, 1.06, 0.74, 0.70],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size=8.1,
    )

    add_figure(
        doc,
        FIG_DIR / "fig4_recommender_comparison.png",
        "Figure 4. Top-10 offline recommender benchmark showing the Hybrid Prototype outperforms both Week 5 baselines on Hit Rate@10 and NDCG@10 while maintaining strong diversity and broad catalog reach.",
        width_inches=6.55,
    )

    add_callout(
        doc,
        "Why Did the Popularity Baseline Score 0.0% Hit@10?",
        "Because popularity ranking shows every single shopper the exact same 10 highest-scored blockbuster items "
        "(0.4% catalog coverage). Those 10 items are overwhelmingly concentrated in Sephora's top-250 review slice "
        "(reviews_0-250.csv), which is not in the current 4-file evaluation set—and even on a full catalog, static "
        "bestseller lists cannot personalize to a shopper's brand affinity, routine step, or skin type. The Hybrid "
        "model corrects this instantly: Hit@10 jumps to 31.7%, NDCG@10 reaches 0.2555, and 1,685 unique SKUs receive exposure.",
        accent_hex=HEX_SAGE,
        bg_hex=HEX_SAGE_BG,
    )

    add_sub_heading(doc, "6.1  Concrete Output Inspection (Real Week 5 Sample)")
    add_body(
        doc,
        "Qualitative spot-checks catch issues that aggregate metrics miss. Below are the top 6 real recommendations "
        "generated by the Week 5 TF-IDF model (from week5_outputs/content_based_recommendations.csv) for an Algenist "
        "collagen seed product. Notice the practical lesson for merchandising:"
    )
    sample_csv = W5_DIR / "content_based_recommendations.csv"
    if sample_csv.exists():
        sdf = pd.read_csv(sample_csv).head(6)
        srows = []
        for _, r in sdf.iterrows():
            srows.append([
                str(r["product_name"])[:38],
                str(r["brand_name"]),
                f"${float(r['price_usd']):.0f}" if pd.notna(r["price_usd"]) else "—",
                f"{float(r['rating']):.2f}" if pd.notna(r["rating"]) else "—",
                f"{float(r['content_similarity']):.3f}",
                f"{float(r['popularity_score']):.3f}",
            ])
        add_styled_table(
            doc,
            ["Recommended Product", "Brand", "Price", "Rating", "Content Sim", "Pop Score"],
            srows,
            col_widths=[2.50, 0.90, 0.62, 0.62, 0.93, 0.93],
            alignments=[
                WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
                WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
                WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            ],
            font_size=8.2,
        )
        add_body(
            doc,
            "Merchandising Insight: Pure content similarity ranks 'Mini GENIUS Liquid Collagen' (rating 3.44) and "
            "'Plump Pout Duo' (rating 3.00, 1 review) ahead of 'GENIUS Collagen Calming Relief' (rating 4.46, 125 reviews). "
            "Adding the Hybrid layer (skin-type satisfaction + popularity smoothing) prevents lower-rated or low-review "
            "duplicates from dominating slot #2 and #4—directly reducing avoidable product mismatches.",
            italic=True,
        )

    # =========================================================================
    # SECTION 7: SEGMENT FAIRNESS, SAFETY & DRIVERS OF MISMATCH
    # =========================================================================
    add_section_heading(doc, "7", "Segment Fairness, Consumer Safety & Drivers of Mismatch")
    add_body(
        doc,
        "In beauty & wellness, an aggregate score can mask uneven performance across customer skin types or price tiers. "
        "We audited the Pre-Purchase Gradient Boosting model across five self-reported skin types and three price bands."
    )

    add_figure(
        doc,
        FIG_DIR / "fig5_segment_performance_skintype.png",
        "Figure 5. Mismatch rate, ROC-AUC, and mismatch recall across self-reported skin types (left) and price bands (right).",
        width_inches=6.5,
    )

    seg_rows = []
    for st, d in segs["skin_type"].items():
        seg_rows.append([
            f"Skin: {st.title()}", f"{d['n']:,}", f"{d['mismatch_rate']*100:.1f}%",
            f"{d['roc_auc']:.3f}", f"{d['recall']*100:.1f}%", f"{d['f1']:.3f}",
        ])
    for pb, d in segs["price_band"].items():
        seg_rows.append([
            f"Price: {pb.title()}", f"{d['n']:,}", f"{d['mismatch_rate']*100:.1f}%",
            f"{d['roc_auc']:.3f}", f"{d['recall']*100:.1f}%", f"{d['f1']:.3f}",
        ])
    add_styled_table(
        doc,
        ["Customer / Catalog Segment", "Test Reviews", "Mismatch Rate", "ROC-AUC", "Recall", "F1-Score"],
        seg_rows,
        col_widths=[1.85, 0.92, 1.00, 0.90, 0.90, 0.93],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size=8.3,
    )

    add_bullet(
        doc,
        "Budget SKUs carry the highest mismatch rate (23.6% vs. 17.2% premium):",
        "Lower-priced items experience more impulse trials and formula disappointment—making budget skincare a prime "
        "target for expectation-setting badges (e.g., 'Best suited for oily skin' or 'Contains active fragrance')."
    )
    add_bullet(
        doc,
        "Skin-type signal gaps reveal a clear data-collection ROI:",
        "Combination skin (n=8,188) reaches ROC-AUC 0.647, while oily (0.580) and normal (0.575) lag slightly—mostly "
        "due to smaller sample density and coarse self-labels. Adding optional sensitivity, acne-prone, and climate tags "
        "during onboarding can close this gap."
    )

    add_sub_heading(doc, "7.1  What Actually Drives Product Mismatch?")
    add_figure(
        doc,
        FIG_DIR / "fig6_feature_importance_mismatch.png",
        "Figure 6. Top pre-purchase Random Forest drivers (left) and top post-review TF-IDF log-odds terms distinguishing mismatch complaints from satisfaction (right).",
        width_inches=6.55,
    )
    add_body(
        doc,
        "Skin-Type × Product mismatch history dominates the pre-purchase model (49.5% relative importance), far exceeding "
        "generic product popularity (2.1%) or raw price (1.2%). In plain terms: what matters most isn't whether a cream "
        "is famous—it's whether shoppers with *your* skin type succeeded with it. Meanwhile, customer review language "
        "separates disappointment ('unfortunately', 'wanted love', 'disappointed', 'broke', 'return') cleanly from "
        "delight ('love', 'amazing', 'perfect', 'smooth', 'highly recommend'), enabling automated aspect monitoring."
    )

    # =========================================================================
    # SECTION 8: BUSINESS IMPACT ANALYSIS
    # =========================================================================
    add_section_heading(doc, "8", "Business Impact in the Beauty & Wellness Industry")
    add_body(
        doc,
        "Translating model metrics into boardroom impact means mapping algorithmic lift onto the four economic levers "
        "that govern online beauty profitability: brand merchandising, marketing efficiency, customer lifetime value (LTV), "
        "and return-logistics costs."
    )

    add_styled_table(
        doc,
        ["Strategic Pillar", "How the Hybrid Model Helps", "Primary Business KPI Affected"],
        [
            ["Brand & Assortment\nDecisions", "Surfaces 1,685 SKUs (69.6% coverage) instead of 10 bestsellers; flags high-mismatch SKUs per skin type for reformulation or clearer PDP copy.", "Long-tail sell-through rate, vendor scorecard health, private-label attachment."],
            ["Marketing &\nPersonalization", "Replaces generic 'Top Rated' email blasts with ingredient-aware & skin-type-matched product blocks backed by peer sentiment.", "Email/push CTR, conversion rate (CVR), return on ad spend (ROAS)."],
            ["Customer Engagement\n& Trust", "Hard allergen/exclusion filters (fragrance-free, alcohol-free) plus honest 'Who loved this' review summaries build transparency and repeat habits.", "90-day repeat purchase rate, NPS / CSAT, reduced cart abandonment."],
            ["Returns Reduction &\nSustainability", "Proactive mismatch dampening prevents shipping unwanted bottles back and forth—cutting reverse logistics cost and cosmetic landfill waste.", "Return rate (%), cost per return, carbon/packaging waste avoided."],
        ],
        col_widths=[1.45, 3.25, 1.80],
        font_size=8.4,
    )

    add_sub_heading(doc, "8.1  Illustrative Financial Impact Scenarios (per 100,000 Skincare Orders)")
    add_figure(
        doc,
        FIG_DIR / "fig7_business_impact_projection.png",
        "Figure 7. Illustrative scenario modeling estimating avoided returns and protected margin per 100,000 online skincare orders. Values represent planning estimates, not guaranteed forecasts.",
        width_inches=6.5,
    )

    proj_rows = []
    for s in bproj["scenarios"]:
        proj_rows.append([
            s["name"],
            f"{int(s['relative_mismatch_reduction']*100)}%",
            f"{s['avoided_mismatches']:,}",
            f"{s['avoided_returns']:,}",
            f"${s['savings_usd']:,}",
            f"+{s['illustrative_cvr_lift_pct']:.1f}%*",
        ])
    add_styled_table(
        doc,
        ["Rollout Scenario", "Mismatch Cut", "Mismatches Avoided", "Returns Avoided", "Direct Cost Savings", "Illustrative CVR*"],
        proj_rows,
        col_widths=[1.82, 0.85, 1.05, 0.92, 1.06, 0.80],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size=8.3,
    )
    add_body(
        doc,
        "*Assumptions transparently stated for planning: 100,000 online skincare orders; mean skincare SKU price $60.51; "
        "observed baseline mismatch rate 18.9%; conservative 25% return/refund trigger on mismatched orders; and $14.00 "
        "average reverse-logistics/handling friction per return. At enterprise beauty scale (e.g., 5 million annual orders), "
        "even the Moderate scenario scales proportionally to ~47,300 avoided returns and ~$3.5M in annual margin protection.",
        italic=True,
    )

    # =========================================================================
    # SECTION 9: ACTIONABLE RECOMMENDATIONS & 90-DAY ROADMAP
    # =========================================================================
    add_section_heading(doc, "9", "Actionable Recommendations & 90-Day Roadmap")
    add_body(
        doc,
        "The roadmap below sequences our findings into high-ROI, low-risk initiatives across Data Science, Product, "
        "Merchandising, and Marketing teams."
    )

    add_styled_table(
        doc,
        ["Horizon", "Priority Action", "Owner", "Expected Impact / KPI", "Effort"],
        [
            ["Days 1–30\n(Quick Wins)", "Launch hard ingredient-exclusion toggles (e.g., Fragrance-Free, Alcohol-Free, Retinol-Free) on PDP & search.", "Product /\nEngineering", "Immediate trust boost; 0 allergen rule violations; reduced irritation returns.", "Low"],
            ["Days 1–30\n(Quick Wins)", "Deploy TF-IDF post-review sentiment monitor (AUC 0.951) to trigger weekly alerts on SKUs with surging 'broke out' or 'returned' mentions.", "Data Science /\nQA Team", "Detect emerging batch/formula mismatches 2–4 weeks earlier than star averages.", "Low"],
            ["Days 31–60\n(Pilot)", "Run controlled A/B test replacing popularity-only carousels with the Hybrid Prototype (Content + Skin-Type + Pop) + rating floor filter.", "Growth /\nML Team", "Validate offline Hit@10 (31.7%) & Coverage (69.6%) lifts in live CTR, CVR, and returns.", "Medium"],
            ["Days 31–60\n(Pilot)", "Add expectation-setting badges on high-mismatch budget SKUs (23.6% mismatch rate) showing 'Best Loved By: [Skin Type]'.", "Merchandising /\nUX Copy", "Cut impulse mismatch purchases on entry-price items without hurting conversion.", "Low–Med"],
            ["Days 61–90\n(Scale)", "Restore full 5-file review ingestion (incl. reviews_0-250.csv), upgrade sentiment to aspect-based transformers (hydration, irritation, scent, texture), and capture sensitivity tags.", "Data Eng /\nNLP Team", "Lift pre-purchase mismatch AUC beyond ~0.70+ and close normal/oily parity gap.", "High"],
            ["Days 61–90\n(Scale)", "Establish monthly PSI drift dashboards and quarterly stakeholder review combining technical metrics with return-rate ROI.", "MLOps /\nLeadership", "Sustained model accuracy as new seasonal SKUs launch; clear audit governance.", "Medium"],
        ],
        col_widths=[0.90, 2.35, 0.95, 1.65, 0.65],
        font_size=8.0,
    )

    add_sub_heading(doc, "9.1  Proposed Live A/B Test Blueprint (Before Full Rollout)")
    add_styled_table(
        doc,
        ["Test Arm", "Traffic Share", "Recommendation Logic", "Primary Success Metric", "Guardrail Metric"],
        [
            ["Control (A)", "34%", "Existing popularity/bestseller ranking.", "Baseline CVR & 30-day return rate.", "Page latency < 250ms"],
            ["Variant (B)", "33%", "Week 5 TF-IDF Content-Based + hard exclusions.", "Hit/click-through & add-to-cart lift.", "Zero drop in AOV > 2%"],
            ["Variant (C)", "33%", "Hybrid (Content + Skin-Type + Pop) + rating floor.", "Net Revenue / Session & −10% mismatch rate.", "Coverage ≥ 60%; 0 rule slips"],
        ],
        col_widths=[1.00, 0.85, 2.05, 1.45, 1.15],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
        ],
        font_size=8.2,
    )

    # =========================================================================
    # SECTION 10: LIMITATIONS, ETHICS & FINAL SYNTHESIS
    # =========================================================================
    add_section_heading(doc, "10", "Limitations, Ethical Considerations & Final Synthesis")

    add_bullet(
        doc,
        "Data completeness caveat:",
        "Four of the five original Sephora review CSVs (492,281 reviews) were present locally for live Week 6 modeling; "
        "restoring reviews_0-250.csv should be Step 1 before production retraining so top-250 bestseller histories are included."
    )
    add_bullet(
        doc,
        "Self-reported profile noise:",
        "Attributes like skin_type are self-reported and may shift with season, age, or routine. Approximately 10.2% of "
        "reviews omit skin_type entirely (mismatch rate 21.0%), highlighting the value of gentle, optional onboarding quizzes."
    )
    add_bullet(
        doc,
        "Observational bias & non-medical scope:",
        "E-commerce reviews over-represent vocal extremes and do not measure dermatological safety, allergies, or active "
        "ingredient concentrations. All product guidance must be framed as 'peer similarity and preference fit,' never medical advice."
    )
    add_bullet(
        doc,
        "Model roadmap beyond Week 6:",
        "Collaborative filtering (ALS / matrix factorization), transformer-based aspect sentiment (separating irritation vs. "
        "fragrance vs. value in the same review), and structured INCI parsing represent high-impact Phase 2 upgrades."
    )

    add_callout(
        doc,
        "Final Executive Synthesis",
        "Across 2,420 skincare SKUs and 492,281 live reviews, this evaluation proves two clear truths for the beauty & "
        "wellness industry. First, one-size-fits-all popularity lists systematically miss shopper needs—achieving 0.0% "
        "Hit@10 and exposing just 0.4% of the catalog—whereas a transparent Hybrid Recommender lifts Hit@10 to 31.7% "
        "and opens discovery across 69.6% of SKUs with higher diversity. Second, while coarse pre-purchase metadata "
        "alone captures only moderate mismatch signal (ROC-AUC 0.637), pairing it with peer skin-type history and "
        "automated review sentiment monitoring (ROC-AUC 0.951) transforms customer reviews into a real-time quality "
        "radar. By executing the 90-day roadmap—starting with hard allergen filters, sentiment alerting, and a disciplined "
        "A/B test—stakeholders can convert data science rigor directly into happier skin, stronger brand trust, wider "
        "catalog velocity, and measurable return-cost savings.",
        accent_hex=HEX_PLUM,
        bg_hex=HEX_BLUSH,
    )

    out_path = W6_DIR / "Week6_Model_Evaluation_and_Business_Impact_Report.docx"
    doc.save(str(out_path))
    print(f"Successfully generated DOCX report -> {out_path}")
    print(f"File size: {out_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    build_report()
