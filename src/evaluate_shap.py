"""Stage 3: Publication-Grade Evaluation Plots & SHAP Explainable AI Analysis.

Generates five 300 DPI engineering figures in outputs/figures/ with clean typography
and explicit physical units (MJ/kg and wt%):
1. parity_actual_vs_predicted.png   : Parity Plot (Actual vs Predicted HHV) comparing
   the Best ML Model against the Channiwala-Parikh (2002) empirical baseline (y=x, R², RMSE).
2. residual_plot.png                : Residual diagnostic plot (Residuals vs Predicted HHV
   + Residual Distribution KDE) checking random scatter and absence of systematic bias.
3. model_comparison_bar.png         : Comparison Bar Chart of Test RMSE (MJ/kg) and R²
   across Linear Regression, Ridge (Best Model), Random Forest, XGBoost, LightGBM, and
   Channiwala-Parikh (2002).
4. shap_summary_beeswarm.png        : SHAP Summary Plot (beeswarm) illustrating how high/low
   chemical compositions (wt% db) shift predicted HHV (MJ/kg).
5. shap_feature_importance_bar.png  : SHAP Feature Importance Bar Plot (Mean |SHAP| in MJ/kg)
   annotated with direction of thermodynamic impact (+ vs -).

Also exports quantitative SHAP & residual diagnostics to outputs/metrics/.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.thermo import channiwala_parikh_hhv

CLEAN_DATA_PATH = ROOT_DIR / "data" / "biomass_clean.csv"
COMPARISON_CSV_PATH = ROOT_DIR / "outputs" / "metrics" / "model_comparison.csv"
BEST_MODEL_PATH = ROOT_DIR / "models" / "best_hhv_model.joblib"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def set_publication_style() -> None:
    """Configure clean publication typography for 300 DPI figures."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.14)
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.7,
            "savefig.dpi": 300,
        }
    )


def generate_parity_plot(
    y_true: np.ndarray,
    y_pred_ml: np.ndarray,
    y_pred_cp: np.ndarray,
    best_model_title: str,
    output_path: Path,
) -> None:
    """1. Parity Plot (Actual vs Predicted HHV): Best ML Model vs Channiwala-Parikh."""
    set_publication_style()

    ml_r2 = r2_score(y_true, y_pred_ml)
    ml_rmse = root_mean_squared_error(y_true, y_pred_ml)
    ml_mae = mean_absolute_error(y_true, y_pred_ml)

    cp_r2 = r2_score(y_true, y_pred_cp)
    cp_rmse = root_mean_squared_error(y_true, y_pred_cp)
    cp_mae = mean_absolute_error(y_true, y_pred_cp)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.7), sharex=True, sharey=True)
    lims = [
        float(min(y_true.min(), y_pred_ml.min(), y_pred_cp.min())) - 1.3,
        float(max(y_true.max(), y_pred_ml.max(), y_pred_cp.max())) + 1.3,
    ]
    line_x = np.linspace(lims[0], lims[1], 200)

    panels = [
        (axes[0], y_pred_ml, f"(a) Model ML Terbaik: {best_model_title}", "#1D6FA5", ml_r2, ml_rmse, ml_mae),
        (axes[1], y_pred_cp, "(b) Rumus Empiris: Channiwala-Parikh (2002)", "#D95F02", cp_r2, cp_rmse, cp_mae),
    ]

    for ax, y_hat, panel_title, color, r2_val, rmse_val, mae_val in panels:
        ax.plot(line_x, line_x, color="#111827", linestyle="--", linewidth=1.6, label="Garis Ideal (y = x)")
        ax.fill_between(
            line_x,
            line_x - 1.5,
            line_x + 1.5,
            color="#9CA3AF",
            alpha=0.17,
            label="Pita Toleransi ±1.5 MJ/kg",
        )
        ax.scatter(
            y_true,
            y_hat,
            c=color,
            s=56,
            alpha=0.84,
            edgecolors="white",
            linewidth=0.75,
            zorder=3,
        )

        metrics_box = (
            f"Data Uji (n = {len(y_true)})\n"
            f"R²   = {r2_val:.4f}\n"
            f"RMSE = {rmse_val:.3f} MJ/kg\n"
            f"MAE  = {mae_val:.3f} MJ/kg"
        )
        ax.text(
            0.05,
            0.95,
            metrics_box,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10.2,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.95},
        )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(panel_title, fontsize=11.8, fontweight="bold", pad=10)
        ax.set_xlabel("HHV Aktual Eksperimental (MJ/kg, dry basis)", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=9.5)

    axes[0].set_ylabel("HHV Prediksi Model (MJ/kg, dry basis)", fontsize=11, fontweight="bold")
    fig.suptitle(
        "Parity Plot Evaluasi Data Uji: Model Machine Learning Terbaik vs Korelasi Channiwala-Parikh",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_residual_plot(
    y_train: np.ndarray,
    y_pred_train: np.ndarray,
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
    best_model_title: str,
    output_path: Path,
) -> dict[str, Any]:
    """2. Residual Plot checking random scatter and absence of systematic bias."""
    set_publication_style()

    res_train = y_train - y_pred_train  # Actual - Predicted (MJ/kg)
    res_test = y_test - y_pred_test

    slope, intercept, r_val, p_slope, _ = stats.linregress(y_pred_test, res_test)
    _, p_zero_bias = stats.ttest_1samp(res_test, popmean=0.0)
    mean_bias_test = float(np.mean(res_test))
    std_res_test = float(np.std(res_test, ddof=1))

    fig, (ax_scat, ax_dist) = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.6),
        gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.22},
    )

    # Panel (a): Residuals vs Predicted HHV
    ax_scat.axhline(0.0, color="#111827", linestyle="--", linewidth=1.6, label="Garis Tanpa Bias (0.00 MJ/kg)")
    ax_scat.axhline(std_res_test, color="#9CA3AF", linestyle=":", linewidth=1.2, label=f"Batas ±1 SD Uji (±{std_res_test:.2f} MJ/kg)")
    ax_scat.axhline(-std_res_test, color="#9CA3AF", linestyle=":", linewidth=1.2)

    ax_scat.scatter(
        y_pred_train,
        res_train,
        color="#93C5FD",
        s=38,
        alpha=0.55,
        edgecolors="none",
        label=f"Data Train (n = {len(y_train)}, Mean = {np.mean(res_train):+.3f} MJ/kg)",
    )
    ax_scat.scatter(
        y_pred_test,
        res_test,
        color="#1D4ED8",
        s=58,
        alpha=0.88,
        edgecolors="white",
        linewidth=0.75,
        zorder=4,
        label=f"Data Test (n = {len(y_test)}, Mean = {mean_bias_test:+.3f} MJ/kg)",
    )

    x_trend = np.linspace(float(min(y_pred_train.min(), y_pred_test.min())), float(max(y_pred_train.max(), y_pred_test.max())), 100)
    ax_scat.plot(
        x_trend,
        slope * x_trend + intercept,
        color="#DC2626",
        linestyle="-.",
        linewidth=1.4,
        label=f"Garis Tren Residual Uji (slope = {slope:+.2f})",
    )

    ax_scat.set_xlabel("HHV Prediksi Model (MJ/kg, dry basis)", fontsize=11, fontweight="bold")
    ax_scat.set_ylabel("Residual = HHV Aktual − HHV Prediksi (MJ/kg)", fontsize=11, fontweight="bold")
    ax_scat.set_title("(a) Sebaran Residual vs Prediksi HHV", fontsize=11.8, fontweight="bold", pad=10)
    ax_scat.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.8)
    sns.despine(ax=ax_scat)

    # Panel (b): Residual Distribution (Histogram + KDE)
    sns.histplot(
        res_test,
        kde=True,
        bins=14,
        color="#1D4ED8",
        alpha=0.52,
        edgecolor="white",
        line_kws={"color": "#1E3A8A", "linewidth": 2.0},
        ax=ax_dist,
    )
    ax_dist.axvline(0.0, color="#111827", linestyle="--", linewidth=1.5, label="Ideal (0.00 MJ/kg)")
    ax_dist.axvline(mean_bias_test, color="#DC2626", linestyle="-.", linewidth=1.5, label=f"Mean ({mean_bias_test:+.3f} MJ/kg)")

    diag_box = (
        f"Uji Bias Sistematis (Test):\n"
        f"Mean Bias = {mean_bias_test:+.3f} MJ/kg\n"
        f"SD Error  = {std_res_test:.3f} MJ/kg\n"
        f"Uji-t Bias=0: p = {p_zero_bias:.3f}"
    )
    ax_dist.text(
        0.97,
        0.95,
        diag_box,
        transform=ax_dist.transAxes,
        va="top",
        ha="right",
        fontsize=9.3,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.95},
    )
    ax_dist.set_xlim(-3.8, 8.2)
    ax_dist.set_xlabel("Residual Error (MJ/kg)", fontsize=11, fontweight="bold")
    ax_dist.set_ylabel("Frekuensi Sampel Uji", fontsize=11, fontweight="bold")
    ax_dist.set_title("(b) Distribusi Residual Data Uji (20%)", fontsize=11.8, fontweight="bold", pad=10)
    ax_dist.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.8)
    sns.despine(ax=ax_dist)

    fig.suptitle(
        f"Diagnostik Residual ({best_model_title}) — Verifikasi Error Acak Tanpa Bias Sistematis",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "test_mean_bias_mj_kg": round(mean_bias_test, 4),
        "test_residual_std_mj_kg": round(std_res_test, 4),
        "zero_bias_ttest_p_value": round(float(p_zero_bias), 4),
        "trend_slope": round(float(slope), 4),
        "trend_r": round(float(r_val), 4),
        "trend_p_value": round(float(p_slope), 4),
        "unbiased_mean": bool(p_zero_bias > 0.05),
    }


def generate_model_comparison_bar(comp_df: pd.DataFrame, output_path: Path) -> None:
    """3. Bar Chart comparing RMSE (MJ/kg) and R² across requested models & scenarios."""
    set_publication_style()

    target_models = [
        "Linear Regression",
        "Ridge Regression",
        "Random Forest",
        "XGBoost",
        "LightGBM",
        "Channiwala-Parikh (2002)",
    ]
    sub = comp_df[comp_df["Model"].isin(target_models)].copy()

    short_sc = {
        "Skenario A (Proksimat)": "Skenario A: Proksimat",
        "Skenario B (Ultimat)": "Skenario B: Ultimat",
        "Skenario C (Gabungan)": "Skenario C: Gabungan",
        "Baseline Empiris (Teknik Kimia)": "Baseline Empiris",
    }
    sub["ShortScenario"] = sub["Scenario"].map(lambda s: short_sc.get(s, s))
    sub["DisplayLabel"] = sub.apply(
        lambda r: (
            "Channiwala-Parikh (2002) [Empiris]"
            if "Channiwala" in r["Model"]
            else f"{r['Model']} [{r['ShortScenario'].split(':')[0]}]"
        ),
        axis=1,
    )
    sub = sub.sort_values("Test_RMSE", ascending=True).reset_index(drop=True)

    palette_map = {
        "Skenario C (Gabungan)": "#4F46E5",
        "Skenario B (Ultimat)": "#0284C7",
        "Skenario A (Proksimat)": "#10B981",
        "Baseline Empiris (Teknik Kimia)": "#EA580C",
    }
    colors = [palette_map.get(sc, "#4B5563") for sc in sub["Scenario"]]

    fig, (ax_rmse, ax_r2) = plt.subplots(1, 2, figsize=(13.8, 7.0), sharey=True)
    y_pos = np.arange(len(sub))

    # Left: Test RMSE (MJ/kg)
    ax_rmse.barh(y_pos, sub["Test_RMSE"], color=colors, height=0.72, alpha=0.9, edgecolor="white")
    cp_rmse_val = float(sub.loc[sub["Model"].str.contains("Channiwala"), "Test_RMSE"].iloc[0])
    ax_rmse.axvline(cp_rmse_val, color="#EA580C", linestyle="--", linewidth=1.3, alpha=0.8)

    for idx, row in sub.iterrows():
        star = " ★ Best CV" if (row["Model"] == "Ridge Regression" and "Skenario C" in row["Scenario"]) else ""
        ax_rmse.text(
            float(row["Test_RMSE"]) + 0.03,
            idx,
            f"{row['Test_RMSE']:.3f} MJ/kg{star}",
            va="center",
            fontsize=9.1,
            fontweight="bold" if star else "normal",
        )

    ax_rmse.set_yticks(y_pos)
    ax_rmse.set_yticklabels(sub["DisplayLabel"], fontsize=9.8)
    ax_rmse.invert_yaxis()
    ax_rmse.set_xlim(0, float(sub["Test_RMSE"].max()) * 1.28)
    ax_rmse.set_xlabel("Test RMSE (MJ/kg) — Lebih Rendah Lebih Akurat", fontsize=10.8, fontweight="bold")
    ax_rmse.set_title("(a) Perbandingan Root Mean Squared Error (MJ/kg)", fontsize=11.8, fontweight="bold", pad=10)

    # Right: Test R²
    ax_r2.barh(y_pos, sub["Test_R2"], color=colors, height=0.72, alpha=0.9, edgecolor="white")
    cp_r2_val = float(sub.loc[sub["Model"].str.contains("Channiwala"), "Test_R2"].iloc[0])
    ax_r2.axvline(cp_r2_val, color="#EA580C", linestyle="--", linewidth=1.3, alpha=0.8)

    for idx, row in sub.iterrows():
        ax_r2.text(
            float(row["Test_R2"]) + 0.012,
            idx,
            f"{row['Test_R2']:.4f}",
            va="center",
            fontsize=9.1,
        )

    ax_r2.set_xlim(0, 0.92)
    ax_r2.set_xlabel("Koefisien Determinasi Test R² (-) — Lebih Tinggi Lebih Baik", fontsize=10.8, fontweight="bold")
    ax_r2.set_title("(b) Perbandingan Skor R² pada Data Uji (20%)", fontsize=11.8, fontweight="bold", pad=10)

    legend_handles = [
        mpatches.Patch(color="#4F46E5", label="Skenario C: Gabungan (Proksimat + Ultimat)"),
        mpatches.Patch(color="#0284C7", label="Skenario B: Ultimat Saja (C, H, O, N, S)"),
        mpatches.Patch(color="#10B981", label="Skenario A: Proksimat Saja (FC, VM, Ash)"),
        mpatches.Patch(color="#EA580C", label="Baseline Empiris: Channiwala-Parikh (2002)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=True,
        facecolor="white",
        fontsize=9.6,
    )
    fig.suptitle(
        "Perbandingan Performa Model Regresi ML vs Rumus Empiris Channiwala-Parikh (2002)",
        fontsize=13.4,
        fontweight="bold",
        y=1.09,
    )
    sns.despine(ax=ax_rmse)
    sns.despine(ax=ax_r2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_and_plot_shap(
    pipe: Any,
    df_train: pd.DataFrame,
    df_all: pd.DataFrame,
    best_model_title: str,
    beeswarm_path: Path,
    bar_path: Path,
) -> pd.DataFrame:
    """4. Compute exact SHAP values (MJ/kg) and save 300 DPI Beeswarm & Feature Importance plots."""
    features: list[str] = list(pipe.feature_names_in_)
    feature_labels_wt = [f"{col} (wt%)" for col in features]

    X_train_scaled = pipe[:-1].transform(df_train[features])
    X_all_scaled = pipe[:-1].transform(df_all[features])
    estimator = pipe.named_steps["model"]

    # Choose optimal exact explainer for the best model family
    model_cls = estimator.__class__.__name__.lower()
    if any(k in model_cls for k in ("linear", "ridge", "lasso", "elastic")):
        masker = shap.maskers.Independent(X_train_scaled, max_samples=len(X_train_scaled))
        explainer = shap.LinearExplainer(estimator, masker)
    elif any(k in model_cls for k in ("forest", "xgb", "lgbm", "tree", "boost")):
        explainer = shap.TreeExplainer(estimator)
    else:
        masker = shap.maskers.Independent(X_train_scaled, max_samples=len(X_train_scaled))
        explainer = shap.Explainer(estimator.predict, masker)

    sv_raw = explainer(X_all_scaled)
    shap_matrix = np.asarray(sv_raw.values, dtype=float)
    base_vals = np.asarray(sv_raw.base_values, dtype=float)

    # Build Explanation object carrying original unscaled wt% feature values for chemical interpretability
    explanation = shap.Explanation(
        values=shap_matrix,
        base_values=base_vals,
        data=df_all[features].to_numpy(dtype=float),
        feature_names=feature_labels_wt,
    )

    # Quantitative summary table
    summary_rows = []
    for idx, col in enumerate(features):
        vals = shap_matrix[:, idx]
        feat_vals = df_all[col].to_numpy(dtype=float)
        corr_dir = float(np.corrcoef(feat_vals, vals)[0, 1])
        summary_rows.append(
            {
                "Feature": col,
                "Feature_Label": feature_labels_wt[idx],
                "Mean_Abs_SHAP_MJ_kg": round(float(np.mean(np.abs(vals))), 4),
                "Max_Positive_SHAP_MJ_kg": round(float(np.max(vals)), 4),
                "Min_Negative_SHAP_MJ_kg": round(float(np.min(vals)), 4),
                "Correlation_Feature_vs_SHAP": round(corr_dir, 4),
                "Thermodynamic_Direction": "Positif (Meningkatkan HHV)" if corr_dir >= 0 else "Negatif (Menurunkan HHV)",
            }
        )
    shap_summary_df = pd.DataFrame(summary_rows).sort_values("Mean_Abs_SHAP_MJ_kg", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Plot 4a: SHAP Summary Plot (Beeswarm) - 300 DPI
    # ------------------------------------------------------------------
    set_publication_style()
    plt.figure(figsize=(9.6, 5.8))
    shap.plots.beeswarm(
        explanation,
        max_display=len(features),
        plot_size=(9.6, 5.8),
        show=False,
    )
    fig_bee = plt.gcf()
    ax_bee = fig_bee.axes[0]
    ax_bee.axvline(0.0, color="#111827", linestyle="--", linewidth=1.2)
    ax_bee.set_xlabel("Nilai SHAP — Dampak terhadap Prediksi HHV (MJ/kg, dry basis)", fontsize=11.2, fontweight="bold")
    ax_bee.set_ylabel("Variabel Komposisi Kimia Biomassa", fontsize=11.2, fontweight="bold")
    ax_bee.set_title(
        f"SHAP Summary Plot (Beeswarm) — Pengaruh Komposisi Kimia terhadap HHV\nModel: {best_model_title} (n = {len(df_all)} sampel)",
        fontsize=12.2,
        fontweight="bold",
        pad=14,
    )
    if len(fig_bee.axes) > 1:
        cbar_ax = fig_bee.axes[1]
        cbar_ax.set_ylabel("Konsentrasi Komponen (wt%, dry basis)", fontsize=10.2, fontweight="bold")

    beeswarm_path.parent.mkdir(parents=True, exist_ok=True)
    fig_bee.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close(fig_bee)

    # ------------------------------------------------------------------
    # Plot 4b: SHAP Feature Importance Bar Plot - 300 DPI
    # ------------------------------------------------------------------
    set_publication_style()
    fig_bar, ax_bar = plt.subplots(figsize=(9.2, 5.4))

    y_idx = np.arange(len(shap_summary_df))
    bar_colors = [
        "#1D6FA5" if "Positif" in d else "#D9534F"
        for d in shap_summary_df["Thermodynamic_Direction"]
    ]

    ax_bar.barh(
        y_idx,
        shap_summary_df["Mean_Abs_SHAP_MJ_kg"],
        color=bar_colors,
        height=0.64,
        alpha=0.9,
        edgecolor="white",
    )

    for i, row in shap_summary_df.iterrows():
        sign_sym = "(+)" if "Positif" in row["Thermodynamic_Direction"] else "(−)"
        ax_bar.text(
            float(row["Mean_Abs_SHAP_MJ_kg"]) + 0.012,
            i,
            f"{row['Mean_Abs_SHAP_MJ_kg']:.3f} MJ/kg  {sign_sym}",
            va="center",
            fontsize=9.8,
            fontweight="bold" if i < 4 else "normal",
        )

    ax_bar.set_yticks(y_idx)
    ax_bar.set_yticklabels(shap_summary_df["Feature_Label"], fontsize=10.6, fontweight="bold")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, float(shap_summary_df["Mean_Abs_SHAP_MJ_kg"].max()) * 1.26)
    ax_bar.set_xlabel("Rata-rata |Nilai SHAP| — Besaran Kontribusi terhadap HHV (MJ/kg)", fontsize=11, fontweight="bold")
    ax_bar.set_ylabel("Fitur Analisis Proksimat & Ultimat (wt%)", fontsize=11, fontweight="bold")
    ax_bar.set_title(
        f"SHAP Feature Importance — Peringkat Kontribusi Variabel Kimia ({best_model_title})",
        fontsize=12.2,
        fontweight="bold",
        pad=12,
    )

    legend_patches = [
        mpatches.Patch(color="#1D6FA5", label="Efek Positif (+): Kenaikan kadar wt% meningkatkan HHV"),
        mpatches.Patch(color="#D9534F", label="Efek Negatif (−): Kenaikan kadar wt% menurunkan HHV"),
    ]
    ax_bar.legend(handles=legend_patches, loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=9.5)
    sns.despine(ax=ax_bar)

    bar_path.parent.mkdir(parents=True, exist_ok=True)
    fig_bar.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close(fig_bar)

    return shap_summary_df


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    print("=" * 80)
    print("TAHAP 3: VISUALISASI PUBLIKASI (300 DPI) & ANALISIS EXPLAINABLE AI (SHAP)")
    print("=" * 80)

    df = pd.read_csv(CLEAN_DATA_PATH)
    comp_df = pd.read_csv(COMPARISON_CSV_PATH)
    pipe = joblib.load(BEST_MODEL_PATH)

    best_model_title = "Ridge Regression — Skenario C"
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        bm = meta.get("best_overall_model", {})
        if bm:
            sc_short = str(bm.get("scenario_name", "")).split("(")[0].strip()
            best_model_title = f"{bm.get('model_name')} — {sc_short}"

    df_train, df_test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    features = list(pipe.feature_names_in_)
    y_train = df_train["HHV"].to_numpy(dtype=float)
    y_test = df_test["HHV"].to_numpy(dtype=float)
    y_pred_train = pipe.predict(df_train[features])
    y_pred_test = pipe.predict(df_test[features])

    y_pred_cp_test = channiwala_parikh_hhv(
        df_test["C"].to_numpy(),
        df_test["H"].to_numpy(),
        df_test["S"].to_numpy(),
        df_test["O"].to_numpy(),
        df_test["N"].to_numpy(),
        df_test["Ash"].to_numpy(),
    )

    parity_path = FIGURES_DIR / "parity_actual_vs_predicted.png"
    residual_path = FIGURES_DIR / "residual_plot.png"
    bar_comp_path = FIGURES_DIR / "model_comparison_bar.png"
    shap_bee_path = FIGURES_DIR / "shap_summary_beeswarm.png"
    shap_bar_path = FIGURES_DIR / "shap_feature_importance_bar.png"

    # 1. Parity Plot
    generate_parity_plot(y_test, y_pred_test, y_pred_cp_test, best_model_title, parity_path)
    print(f"[1/5] Parity Plot disimpan ke               : {parity_path}")

    # 2. Residual Plot
    res_diag = generate_residual_plot(y_train, y_pred_train, y_test, y_pred_test, best_model_title, residual_path)
    print(f"[2/5] Residual Plot disimpan ke             : {residual_path}")
    print(
        f"      Diagnostik Residual Test -> Mean Bias = {res_diag['test_mean_bias_mj_kg']:+.4f} MJ/kg | "
        f"Trend slope = {res_diag['trend_slope']:+.4f} (p = {res_diag['trend_p_value']:.3f})"
    )

    # 3. Model Comparison Bar Chart
    generate_model_comparison_bar(comp_df, bar_comp_path)
    print(f"[3/5] Model Comparison Bar Chart disimpan ke: {bar_comp_path}")

    # 4 & 5. SHAP Summary Beeswarm & Feature Importance Bar Plot
    shap_df = compute_and_plot_shap(pipe, df_train, df, best_model_title, shap_bee_path, shap_bar_path)
    print(f"[4/5] SHAP Summary Beeswarm disimpan ke     : {shap_bee_path}")
    print(f"[5/5] SHAP Feature Importance disimpan ke   : {shap_bar_path}")

    # Save quantitative SHAP & residual reports
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    shap_csv_path = METRICS_DIR / "shap_feature_importance.csv"
    diag_json_path = METRICS_DIR / "shap_and_residual_diagnostics.json"
    shap_df.to_csv(shap_csv_path, index=False, encoding="utf-8")
    diag_json_path.write_text(
        json.dumps(
            {
                "best_model": best_model_title,
                "residual_diagnostics": res_diag,
                "shap_ranking": shap_df.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n[PERINGKAT SHAP FEATURE IMPORTANCE (MJ/kg)]")
    print(shap_df[["Feature_Label", "Mean_Abs_SHAP_MJ_kg", "Thermodynamic_Direction"]].to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
