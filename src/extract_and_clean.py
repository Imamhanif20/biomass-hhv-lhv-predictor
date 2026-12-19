"""Stage 1: Extract Biomass Dataset from Word (.docx), Domain Cleaning & EDA.

Workflow:
1. Extract main 315-row biomass table from data/Supplementary_Table1.docx
   (skipping the colour legend table at the top) -> data/biomass_raw.csv.
2. Standardize column names to:
   No, Material, Category, Ash, VM, FC, C, H, O, N, S, HHV, Reference
   and ensure all numerical feature/target columns are float64.
3. Chemical Engineering Domain Validation:
   a) Detect and drop cross-reference duplicates with identical numerical
      composition & HHV (Ash, VM, FC, C, H, O, N, S, HHV).
   b) Proximate mass balance (Ash + VM + FC): detect manure samples reported
      with VM & FC on a dry ash-free (daf) basis (VM + FC ≈ 100%, Ash + VM + FC > 105%)
      and stoichiometrically convert VM & FC to dry basis (wt% db); filter any
      remaining proximate violations (< 90% or > 105%).
   c) Ultimate mass balance (C + H + O + N + S + Ash): identify and filter rows
      with total < 90% or > 105% (rather than forcing proportional scaling that
      would distort C/H/O-to-HHV thermodynamics).
4. Save cleaned dataset -> data/biomass_clean.csv and audit reports -> outputs/metrics/.
5. Generate 300 DPI EDA figures -> outputs/figures/:
   - Distribution of HHV per Feedstock Category (boxplot)
   - Correlation Heatmap of all numerical analytical variables
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from docx import Document
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parent.parent
DOCX_PATH = ROOT_DIR / "data" / "Supplementary_Table1.docx"
RAW_CSV_PATH = ROOT_DIR / "data" / "biomass_raw.csv"
CLEAN_CSV_PATH = ROOT_DIR / "data" / "biomass_clean.csv"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"

STANDARD_COLUMNS = [
    "No",
    "Material",
    "Category",
    "Ash",
    "VM",
    "FC",
    "C",
    "H",
    "O",
    "N",
    "S",
    "HHV",
    "Reference",
]

NUMERIC_COLS = ["Ash", "VM", "FC", "C", "H", "O", "N", "S", "HHV"]
PROXIMATE_COLS = ["Ash", "VM", "FC"]
ULTIMATE_COLS = ["C", "H", "O", "N", "S"]

MASS_BALANCE_MIN = 90.0
MASS_BALANCE_MAX = 105.0

FOOTNOTE_TEXT_FIXES = {
    "Pepper plantb": "Pepper plant",
    "Biomass mixb": "Biomass mix",
    "Sugarcane bagasseb": "Sugarcane bagasse",
    "Rice huskb": "Rice husk",
    "Olive pittsb": "Olive pits",
    "Pistachio shellb": "Pistachio shell",
    "Almond shellsb": "Almond shells",
    "Miscanthus (I,": "Miscanthus (I)",
    "Miscanthus (II,": "Miscanthus (II)",
    "Virginia Mallow (I,": "Virginia Mallow (I)",
}

CATEGORY_STANDARD_MAP = {
    "grass/plant": "Grass/Plant",
    "husk/shell/pit": "Husk/Shell/Pit",
    "manure": "Manure",
    "organic residue/product": "Organic Residue/Product",
    "straw (stalk/cob/ear)": "Straw (Stalk/Cob/Ear)",
    "untreated wood": "Untreated Wood",
}


def extract_main_table_from_docx(docx_path: Path, raw_csv_path: Path) -> pd.DataFrame:
    """Extract main 315-row dataset table from Word document, skipping colour legend table."""
    if not docx_path.exists():
        raise FileNotFoundError(f"File dokumen sumber tidak ditemukan: {docx_path}")

    doc = Document(str(docx_path))
    selected_table = None
    skipped_tables_info: list[str] = []

    for idx, table in enumerate(doc.tables):
        n_rows = len(table.rows)
        n_cols = len(table.columns)
        first_row_cells = [cell.text.strip() for cell in table.rows[0].cells] if n_rows > 0 else []
        header_joined = " | ".join(first_row_cells)

        if n_cols >= 10 and any("HHV" in c.upper() for c in first_row_cells):
            selected_table = table
            print(f"[EKSTRAKSI] Memilih Tabel #{idx} sebagai tabel data utama ({n_rows - 1} baris data, {n_cols} kolom).")
            break
        else:
            skipped_tables_info.append(f"Tabel #{idx} ({n_rows} baris x {n_cols} kolom; sampel isi: {header_joined[:50]!r})")

    for info in skipped_tables_info:
        print(f"[EKSTRAKSI] Mengabaikan tabel non-data (colour legend): {info}")

    if selected_table is None:
        raise ValueError(f"Tabel data utama tidak ditemukan di dalam {docx_path}")

    headers = [re.sub(r"\s+", " ", cell.text.strip()) for cell in selected_table.rows[0].cells]
    records: list[list[str]] = []
    for row in selected_table.rows[1:]:
        values = [re.sub(r"\s+", " ", cell.text.strip()) for cell in row.cells]
        if any(v != "" for v in values):
            records.append(values)

    df_raw = pd.DataFrame(records, columns=headers)
    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(raw_csv_path, index=False, encoding="utf-8")
    print(f"[EKSTRAKSI] Berhasil menyimpan tabel mentah ke: {raw_csv_path} ({len(df_raw)} baris x {df_raw.shape[1]} kolom)")
    return df_raw


def standardize_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, clean text artifacts, and cast numeric columns to float64."""
    rename_map = {
        "No.": "No",
        "Material": "Material",
        "Feedstock Category": "Category",
        "Ash (wt% db)": "Ash",
        "VM (wt% db)": "VM",
        "FC (wt% db)": "FC",
        "C (wt% db)": "C",
        "H (wt% db)": "H",
        "O (wt% db)": "O",
        "N (wt% db)": "N",
        "S (wt% db)": "S",
        "HHV (MJ/kg)": "HHV",
        "Reference": "Reference",
    }

    df = df_raw.rename(columns=rename_map).copy()
    missing_std = [c for c in STANDARD_COLUMNS if c not in df.columns]
    if missing_std:
        raise KeyError(f"Kolom standar tidak lengkap setelah pemetaan: {missing_std}")
    df = df[STANDARD_COLUMNS].copy()

    # Clean Material & Category strings
    def _clean_material(val: str) -> str:
        s = str(val).strip()
        s = FOOTNOTE_TEXT_FIXES.get(s, s)
        if s and s[0].islower():
            s = s[0].upper() + s[1:]
        return s

    df["Material"] = df["Material"].map(_clean_material)
    df["Category"] = (
        df["Category"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda c: CATEGORY_STANDARD_MAP.get(c, c.title()))
    )
    df["Reference"] = df["Reference"].astype(str).str.strip()

    # Convert No to int and all analytical/target numeric columns strictly to float64
    df["No"] = pd.to_numeric(df["No"], errors="raise").astype(int)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")

    return df


def run_chemical_domain_cleaning(df_std: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Perform cross-reference deduplication and proximate/ultimate mass-balance validation."""
    report: dict[str, Any] = {
        "initial_rows": int(len(df_std)),
        "mass_balance_thresholds_pct": {"min": MASS_BALANCE_MIN, "max": MASS_BALANCE_MAX},
    }

    work = df_std.copy()

    # ------------------------------------------------------------------
    # (a) Duplicate detection & removal on identical numeric composition + HHV
    # ------------------------------------------------------------------
    rounded_key_df = work[NUMERIC_COLS].round(4)
    dup_mask = rounded_key_df.duplicated(keep="first")
    duplicate_records: list[dict[str, Any]] = []

    if dup_mask.any():
        for dup_idx in work.index[dup_mask]:
            dup_row = work.loc[dup_idx]
            match_mask = (rounded_key_df == rounded_key_df.loc[dup_idx]).all(axis=1)
            first_idx = work.index[match_mask][0]
            kept_row = work.loc[first_idx]
            duplicate_records.append(
                {
                    "dropped_No": int(dup_row["No"]),
                    "dropped_Material": str(dup_row["Material"]),
                    "dropped_Reference": str(dup_row["Reference"]),
                    "kept_No": int(kept_row["No"]),
                    "kept_Material": str(kept_row["Material"]),
                    "kept_Reference": str(kept_row["Reference"]),
                    "HHV": float(dup_row["HHV"]),
                }
            )

    work = work.loc[~dup_mask].copy().reset_index(drop=True)
    report["duplicates_removed_count"] = len(duplicate_records)
    report["rows_after_deduplication"] = int(len(work))
    report["duplicates_detail"] = duplicate_records

    # ------------------------------------------------------------------
    # (b.1) Proximate Mass Balance Check (Ash + VM + FC)
    # Detect DAF proximate reporting (VM + FC ≈ 100%, Ash + VM + FC > 105%)
    # and convert stoichiometrically from wt% daf to wt% db.
    # ------------------------------------------------------------------
    prox_sum_raw = work["Ash"] + work["VM"] + work["FC"]
    vm_fc_sum_raw = work["VM"] + work["FC"]

    raw_prox_anomalies_mask = (prox_sum_raw > MASS_BALANCE_MAX) | (prox_sum_raw < MASS_BALANCE_MIN)
    report["raw_proximate_anomalies_detected"] = int(raw_prox_anomalies_mask.sum())

    daf_mask = (prox_sum_raw > MASS_BALANCE_MAX) & (vm_fc_sum_raw >= 99.0) & (vm_fc_sum_raw <= 101.0)
    daf_conversions: list[dict[str, Any]] = []

    for idx in work.index[daf_mask]:
        ash = float(work.at[idx, "Ash"])
        vm_daf = float(work.at[idx, "VM"])
        fc_daf = float(work.at[idx, "FC"])
        vm_fc_total = vm_daf + fc_daf

        # Exact stoichiometric conversion from dry ash-free (daf) to dry basis (db)
        scale_to_db = (100.0 - ash) / vm_fc_total
        vm_db = round(vm_daf * scale_to_db, 2)
        fc_db = round(fc_daf * scale_to_db, 2)

        daf_conversions.append(
            {
                "No": int(work.at[idx, "No"]),
                "Material": str(work.at[idx, "Material"]),
                "Category": str(work.at[idx, "Category"]),
                "Reference": str(work.at[idx, "Reference"]),
                "Ash_db": ash,
                "VM_daf_before": vm_daf,
                "FC_daf_before": fc_daf,
                "Proximate_Sum_before": round(ash + vm_daf + fc_daf, 2),
                "VM_db_after": vm_db,
                "FC_db_after": fc_db,
                "Proximate_Sum_after": round(ash + vm_db + fc_db, 2),
            }
        )
        work.at[idx, "VM"] = float(vm_db)
        work.at[idx, "FC"] = float(fc_db)

    report["proximate_daf_to_db_converted_count"] = len(daf_conversions)
    report["proximate_daf_to_db_detail"] = daf_conversions

    # Filter any remaining proximate mass-balance violations (< 90% or > 105%)
    prox_sum_post = work["Ash"] + work["VM"] + work["FC"]
    prox_violation_mask = (prox_sum_post < MASS_BALANCE_MIN) | (prox_sum_post > MASS_BALANCE_MAX)
    prox_dropped_records: list[dict[str, Any]] = []
    for idx in work.index[prox_violation_mask]:
        r = work.loc[idx]
        prox_dropped_records.append(
            {
                "No": int(r["No"]),
                "Material": str(r["Material"]),
                "Category": str(r["Category"]),
                "Reference": str(r["Reference"]),
                "Proximate_Sum": round(float(prox_sum_post.loc[idx]), 2),
            }
        )
    work = work.loc[~prox_violation_mask].copy().reset_index(drop=True)
    report["proximate_filtered_after_conversion_count"] = len(prox_dropped_records)
    report["proximate_filtered_detail"] = prox_dropped_records

    # ------------------------------------------------------------------
    # (b.2) Ultimate Mass Balance Check (C + H + O + N + S + Ash)
    # Filter rows where Ultimate + Ash < 90% or > 105%, plus any negative values
    # ------------------------------------------------------------------
    chons_sum = work[ULTIMATE_COLS].sum(axis=1)
    ult_total = chons_sum + work["Ash"]
    negative_mask = (work[NUMERIC_COLS] < 0).any(axis=1)
    ult_low_mask = ult_total < MASS_BALANCE_MIN
    ult_high_mask = ult_total > MASS_BALANCE_MAX
    ult_violation_mask = negative_mask | ult_low_mask | ult_high_mask

    ult_dropped_records: list[dict[str, Any]] = []
    for idx in work.index[ult_violation_mask]:
        r = work.loc[idx]
        u_tot = float(ult_total.loc[idx])
        reason = (
            "negative_value"
            if bool(negative_mask.loc[idx])
            else ("ultimate_sum_below_90%" if u_tot < MASS_BALANCE_MIN else "ultimate_sum_above_105%")
        )
        ult_dropped_records.append(
            {
                "No": int(r["No"]),
                "Material": str(r["Material"]),
                "Category": str(r["Category"]),
                "Reference": str(r["Reference"]),
                "CHONS_sum": round(float(chons_sum.loc[idx]), 2),
                "Ash": round(float(r["Ash"]), 2),
                "Ultimate_plus_Ash_Total": round(u_tot, 2),
                "HHV": round(float(r["HHV"]), 2),
                "reason": reason,
            }
        )

    work = work.loc[~ult_violation_mask].copy().reset_index(drop=True)

    # Ensure float64 strictly preserved on all 9 numeric feature/target columns
    for col in NUMERIC_COLS:
        work[col] = work[col].astype("float64")

    report["ultimate_anomalies_filtered_count"] = len(ult_dropped_records)
    report["ultimate_below_90_count"] = sum(1 for x in ult_dropped_records if x["reason"] == "ultimate_sum_below_90%")
    report["ultimate_above_105_count"] = sum(1 for x in ult_dropped_records if x["reason"] == "ultimate_sum_above_105%")
    report["ultimate_filtered_detail"] = ult_dropped_records
    report["engineering_decision_rationale"] = {
        "proximate_manure_daf": (
            "24 sampel Manure dari Ref [26] memiliki VM + FC = 99.99%-100.04% (basis daf) sedangkan Ash "
            "sudah dalam basis kering (wt% db). Dikonversi secara stoikiometri eksak ke dry basis: "
            "VM_db = VM_daf * (100 - Ash)/(VM_daf + FC_daf) dan FC_db = FC_daf * (100 - Ash)/(VM_daf + FC_daf) "
            "agar tidak mendistorsi fisika data sekaligus menyelamatkan sampel Manure yang ultimatnya valid."
        ),
        "ultimate_anomalies": (
            "22 sampel dengan C + H + O + N + S + Ash < 90% (18 baris, defisit hingga 57.17%) atau > 105% "
            "(4 baris, hingga 115.43%) difilter/dieliminasi (bukan dinormalisasi proporsional), karena defisit "
            "berasal dari kadar air as-received atau komponen inorganik tak terukur; penskalaan paksa C dan H "
            "akan memalsukan rasio unsur terhadap nilai eksperimental HHV."
        ),
    }
    report["final_clean_rows"] = int(len(work))
    report["total_rows_removed"] = int(report["initial_rows"] - report["final_clean_rows"])
    report["retention_rate_pct"] = round(report["final_clean_rows"] / report["initial_rows"] * 100.0, 2)
    report["category_distribution_clean"] = {
        str(k): int(v) for k, v in work["Category"].value_counts().items()
    }
    report["numeric_dtypes"] = {col: str(work[col].dtype) for col in NUMERIC_COLS}
    report["mass_balance_range_clean"] = {
        "proximate_min": round(float((work["Ash"] + work["VM"] + work["FC"]).min()), 2),
        "proximate_max": round(float((work["Ash"] + work["VM"] + work["FC"]).max()), 2),
        "ultimate_min": round(float((work[ULTIMATE_COLS].sum(axis=1) + work["Ash"]).min()), 2),
        "ultimate_max": round(float((work[ULTIMATE_COLS].sum(axis=1) + work["Ash"]).max()), 2),
    }

    return work, report


def plot_hhv_boxplot_by_category(df_clean: pd.DataFrame, output_path: Path) -> None:
    """Generate 300 DPI boxplot of HHV distribution across Feedstock Categories."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

    # Sort categories by descending median HHV
    medians = df_clean.groupby("Category")["HHV"].median().sort_values(ascending=False)
    order = list(medians.index)
    counts = df_clean["Category"].value_counts()

    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    palette = sns.color_palette("Set2", n_colors=len(order))

    sns.boxplot(
        data=df_clean,
        x="HHV",
        y="Category",
        order=order,
        hue="Category",
        hue_order=order,
        palette=palette,
        legend=False,
        width=0.56,
        fliersize=0,  # Avoid double-plotting outliers over stripplot
        boxprops={"alpha": 0.85, "edgecolor": "#333333", "linewidth": 1.1},
        medianprops={"color": "#111111", "linewidth": 2.0},
        whiskerprops={"color": "#333333", "linewidth": 1.1},
        capprops={"color": "#333333", "linewidth": 1.1},
        ax=ax,
    )

    sns.stripplot(
        data=df_clean,
        x="HHV",
        y="Category",
        order=order,
        color="#1F2937",
        size=4.2,
        jitter=0.18,
        alpha=0.55,
        ax=ax,
    )

    overall_mean = float(df_clean["HHV"].mean())
    ax.axvline(
        overall_mean,
        color="#C0392B",
        linestyle="--",
        linewidth=1.6,
        label=f"Rata-rata Keseluruhan: {overall_mean:.2f} MJ/kg (n={len(df_clean)})",
    )

    y_labels = [f"{cat}\n(n = {counts[cat]})" for cat in order]
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(y_labels, fontsize=10.5)
    ax.set_xlabel("Higher Heating Value, HHV (MJ/kg, dry basis)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Kategori Biomassa (Feedstock Category)", fontsize=11.5, fontweight="bold")
    ax.set_title(
        "Distribusi Higher Heating Value (HHV) per Kategori Biomassa (Dataset Bersih)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)
    sns.despine(ax=ax)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df_clean: pd.DataFrame, output_path: Path) -> None:
    """Generate 300 DPI Pearson correlation heatmap for all numerical analytical variables."""
    sns.set_theme(style="white", context="paper", font_scale=1.1)

    corr = df_clean[NUMERIC_COLS].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(8.8, 7.4))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.75,
        linecolor="#F3F4F6",
        annot_kws={"size": 9.5},
        cbar_kws={"shrink": 0.82, "label": "Koefisien Korelasi Pearson (r)"},
        ax=ax,
    )

    ax.set_title(
        "Correlation Heatmap Variabel Proksimat, Ultimat, dan HHV Biomassa",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=0, fontsize=10.5, fontweight="bold")
    plt.yticks(rotation=0, fontsize=10.5, fontweight="bold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_markdown_cleaning_report(report: dict[str, Any], md_path: Path) -> None:
    """Save a human-readable Markdown summary of the chemical engineering cleaning audit."""
    lines = [
        "# Laporan Pembersihan Data & Validasi Neraca Massa Biomassa (Tahap 1)",
        "",
        "## Ringkasan Alur Data",
        f"- **Jumlah baris awal (`biomass_raw.csv`)**: {report['initial_rows']} baris",
        f"- **Duplikat identik lintas-referensi dihapus**: {report['duplicates_removed_count']} baris (tersisa {report['rows_after_deduplication']} baris)",
        f"- **Anomali Proksimat terdeteksi (`Ash + VM + FC > 105%`)**: {report['raw_proximate_anomalies_detected']} baris Manure (Ref `[26]`, basis `daf` dikonversi stoikiometri ke `db`)",
        f"- **Baris difilter karena Proksimat setelah konversi `daf -> db`**: {report['proximate_filtered_after_conversion_count']} baris",
        f"- **Anomali Ultimat (`C + H + O + N + S + Ash < 90%` atau `> 105%`) difilter**: {report['ultimate_anomalies_filtered_count']} baris ({report['ultimate_below_90_count']} baris `< 90%`, {report['ultimate_above_105_count']} baris `> 105%`)",
        f"- **Jumlah baris akhir bersih (`biomass_clean.csv`)**: **{report['final_clean_rows']} baris** (retensi {report['retention_rate_pct']}%)",
        "",
        "## Distribusi Kategori pada Dataset Bersih",
    ]
    for cat, cnt in report["category_distribution_clean"].items():
        lines.append(f"- **{cat}**: {cnt} sampel")

    lines.extend(
        [
            "",
            "## Rentang Neraca Massa Dataset Bersih",
            f"- **Proksimat (`Ash + VM + FC`)**: {report['mass_balance_range_clean']['proximate_min']:.2f}% – {report['mass_balance_range_clean']['proximate_max']:.2f}%",
            f"- **Ultimat (`C + H + O + N + S + Ash`)**: {report['mass_balance_range_clean']['ultimate_min']:.2f}% – {report['mass_balance_range_clean']['ultimate_max']:.2f}%",
        ]
    )
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("=" * 76)
    print("TAHAP 1: EKSTRAKSI WORD (.DOCX), VALIDASI NERACA MASSA & EDA BIOMASSA")
    print("=" * 76)

    # 1. Extract from Word to data/biomass_raw.csv
    df_raw = extract_main_table_from_docx(DOCX_PATH, RAW_CSV_PATH)

    # 2. Standardize columns & cast float64
    df_std = standardize_dataframe(df_raw)
    print("\n[STANDARISASI] Kolom hasil standarisasi & tipe data:")
    for col in df_std.columns:
        print(f"  - {col:12s} : {df_std[col].dtype}")

    # 3. Chemical engineering domain cleaning
    df_clean, report = run_chemical_domain_cleaning(df_std)

    print("\n[VALIDASI TEKNIK KIMIA] Ringkasan Pembersihan:")
    print(f"  - Baris awal (ekstraksi Word)                   : {report['initial_rows']}")
    print(f"  - Duplikat komposisi & HHV identik dihapus      : -{report['duplicates_removed_count']} (sisa {report['rows_after_deduplication']})")
    print(f"  - Sampel Manure Ref [26] dikonversi (daf -> db) : {report['proximate_daf_to_db_converted_count']} baris")
    print(f"  - Baris difilter karena Proksimat pasca-konversi: -{report['proximate_filtered_after_conversion_count']}")
    print(
        f"  - Baris difilter karena Ultimat (<90% / >105%)  : -{report['ultimate_anomalies_filtered_count']} "
        f"(<90%: {report['ultimate_below_90_count']}, >105%: {report['ultimate_above_105_count']})"
    )
    print(f"  - Baris akhir bersih (biomass_clean.csv)        : {report['final_clean_rows']} ({report['retention_rate_pct']}%)")
    print(
        f"  - Rentang Proksimat bersih (Ash+VM+FC)          : "
        f"{report['mass_balance_range_clean']['proximate_min']:.2f}% s/d {report['mass_balance_range_clean']['proximate_max']:.2f}%"
    )
    print(
        f"  - Rentang Ultimat bersih (CHONS+Ash)            : "
        f"{report['mass_balance_range_clean']['ultimate_min']:.2f}% s/d {report['mass_balance_range_clean']['ultimate_max']:.2f}%"
    )

    # 4. Save clean dataset & audit reports
    CLEAN_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(CLEAN_CSV_PATH, index=False, encoding="utf-8", float_format="%.2f")
    print(f"\n[OUTPUT] Dataset bersih disimpan ke : {CLEAN_CSV_PATH}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    json_report_path = METRICS_DIR / "cleaning_report.json"
    md_report_path = METRICS_DIR / "cleaning_report.md"
    with json_report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    write_markdown_cleaning_report(report, md_report_path)
    print(f"[OUTPUT] Laporan pembersihan disimpan ke:\n  - {json_report_path}\n  - {md_report_path}")

    # 5. Generate 300 DPI EDA figures
    boxplot_path = FIGURES_DIR / "hhv_by_category_boxplot.png"
    heatmap_path = FIGURES_DIR / "correlation_heatmap.png"
    plot_hhv_boxplot_by_category(df_clean, boxplot_path)
    plot_correlation_heatmap(df_clean, heatmap_path)
    print(f"[OUTPUT] Grafik EDA (300 DPI) disimpan ke:\n  - {boxplot_path}\n  - {heatmap_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
