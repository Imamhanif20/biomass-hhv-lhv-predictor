"""Simulation & Visual Evaluation Script for Stage 2 Biomass HHV/LHV Models.

Generates three 300 DPI engineering figures in outputs/figures/:
1. parity_actual_vs_predicted.png : Parity plot comparing Best ML Pipeline vs
   Channiwala-Parikh (2002) on the held-out 20% Test set (n = 56).
2. model_comparison_bar.png       : Grouped comparison of Test R2 & Test RMSE
   across Scenarios A (Proximate), B (Ultimate), C (Combined), and baseline.
3. lhv_moisture_simulation.png    : Thermodynamic simulation of as-received LHV
   (LHV_ar) vs Moisture content (M = 0-60 wt%) for representative biomasses.

Also exports exact fitted pipeline parameters & test-set predictions to
outputs/metrics/simulation_export.json for interactive dashboard verification.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.thermo import calculate_lhv_ar, calculate_lhv_db, channiwala_parikh_hhv

CLEAN_DATA_PATH = ROOT_DIR / "data" / "biomass_clean.csv"
COMPARISON_CSV_PATH = ROOT_DIR / "outputs" / "metrics" / "model_comparison.csv"
BEST_MODEL_PATH = ROOT_DIR / "models" / "best_hhv_model.joblib"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
SIM_EXPORT_PATH = ROOT_DIR / "outputs" / "metrics" / "simulation_export.json"


def plot_parity_comparison(
    df_test: pd.DataFrame,
    y_pred_ml: np.ndarray,
    y_pred_cp: np.ndarray,
    ml_label: str,
    out_path: Path,
) -> None:
    """Create 300 DPI side-by-side parity plot: Best ML Model vs Channiwala-Parikh."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    y_true = df_test["HHV"].to_numpy()

    ml_r2 = r2_score(y_true, y_pred_ml)
    ml_rmse = root_mean_squared_error(y_true, y_pred_ml)
    ml_mae = mean_absolute_error(y_true, y_pred_ml)

    cp_r2 = r2_score(y_true, y_pred_cp)
    cp_rmse = root_mean_squared_error(y_true, y_pred_cp)
    cp_mae = mean_absolute_error(y_true, y_pred_cp)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6), sharex=True, sharey=True)
    lims = [
        min(y_true.min(), y_pred_ml.min(), y_pred_cp.min()) - 1.2,
        max(y_true.max(), y_pred_ml.max(), y_pred_cp.max()) + 1.2,
    ]
    grid_x = np.linspace(lims[0], lims[1], 100)

    panels = [
        (axes[0], y_pred_ml, f"Model ML: {ml_label}", "#1D6FA5", ml_r2, ml_rmse, ml_mae),
        (axes[1], y_pred_cp, "Baseline Empiris: Channiwala-Parikh (2002)", "#D95F02", cp_r2, cp_rmse, cp_mae),
    ]

    for ax, y_hat, title, color, r2_v, rmse_v, mae_v in panels:
        ax.plot(grid_x, grid_x, color="#111827", linestyle="--", linewidth=1.6, label="Garis Ideal (y = x)")
        ax.fill_between(
            grid_x,
            grid_x - 1.5,
            grid_x + 1.5,
            color="#9CA3AF",
            alpha=0.16,
            label="Pita Toleransi ±1.5 MJ/kg",
        )
        ax.scatter(
            y_true,
            y_hat,
            c=color,
            s=54,
            alpha=0.82,
            edgecolors="white",
            linewidth=0.7,
        )
        stats_box = (
            f"Test n = {len(y_true)}\n"
            f"R²   = {r2_v:.4f}\n"
            f"RMSE = {rmse_v:.3f} MJ/kg\n"
            f"MAE  = {mae_v:.3f} MJ/kg"
        )
        ax.text(
            0.05,
            0.95,
            stats_box,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.94},
        )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("HHV Aktual Eksperimental (MJ/kg, db)", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    axes[0].set_ylabel("HHV Prediksi (MJ/kg, db)", fontsize=11, fontweight="bold")
    fig.suptitle(
        "Parity Plot Evaluasi Data Test (20%): Model Machine Learning vs Korelasi Empiris",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_bars(comp_df: pd.DataFrame, out_path: Path) -> None:
    """Create 300 DPI horizontal bar chart comparing Test RMSE and Test R2 across models."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)

    # Filter core 5 algorithms + Channiwala-Parikh so plot is crisp and easy to read
    core_models = [
        "Linear Regression",
        "Ridge Regression",
        "Random Forest",
        "XGBoost",
        "LightGBM",
        "Channiwala-Parikh (2002)",
    ]
    sub = comp_df[comp_df["Model"].isin(core_models)].copy()
    sub["Label"] = sub["Model"] + "  [" + sub["Scenario"].str.replace(" (Teknik Kimia)", "", regex=False) + "]"
    sub = sub.sort_values("Test_RMSE", ascending=True).reset_index(drop=True)

    palette_map = {
        "Skenario A (Proksimat)": "#66C2A5",
        "Skenario B (Ultimat)": "#3288BD",
        "Skenario C (Gabungan)": "#5E4FA2",
        "Baseline Empiris (Teknik Kimia)": "#E66101",
    }
    bar_colors = [palette_map.get(sc, "#4B5563") for sc in sub["Scenario"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.8), sharey=True)
    y_pos = np.arange(len(sub))

    ax1.barh(y_pos, sub["Test_RMSE"], color=bar_colors, alpha=0.9, edgecolor="white")
    for idx, val in enumerate(sub["Test_RMSE"]):
        ax1.text(val + 0.025, idx, f"{val:.3f}", va="center", fontsize=9.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sub["Label"], fontsize=9.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, float(sub["Test_RMSE"].max()) * 1.16)
    ax1.set_xlabel("Test RMSE (MJ/kg) — Semakin Kecil Semakin Baik", fontsize=10.8, fontweight="bold")
    ax1.set_title("Perbandingan Error Prediksi (Test RMSE)", fontsize=12, fontweight="bold")

    ax2.barh(y_pos, sub["Test_R2"], color=bar_colors, alpha=0.9, edgecolor="white")
    for idx, val in enumerate(sub["Test_R2"]):
        ax2.text(val + 0.012, idx, f"{val:.3f}", va="center", fontsize=9.2)
    ax2.set_xlim(0, 0.92)
    ax2.set_xlabel("Test R² — Semakin Mendekati 1.0 Semakin Baik", fontsize=10.8, fontweight="bold")
    ax2.set_title("Perbandingan Koefisien Determinasi (Test R²)", fontsize=12, fontweight="bold")

    fig.suptitle(
        "Evaluasi Performa Model Machine Learning Across Skenario A, B, C vs Channiwala-Parikh (2002)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    sns.despine(ax=ax1)
    sns.despine(ax=ax2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lhv_moisture_simulation(df: pd.DataFrame, pipe, out_path: Path) -> list[dict]:
    """Simulate LHV_ar across Moisture M = 0..60 wt% for 5 representative biomass samples."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    features = list(pipe.feature_names_in_)

    # Pick 5 well-known representative samples spanning the 6 categories
    target_names = ["Douglass fir", "Walnut shell", "Alfalfa Stem", "Rice husk", "Cattle manure, fresh"]
    selected_rows = []
    for name in target_names:
        matches = df[df["Material"].str.lower() == name.lower()]
        if not matches.empty:
            selected_rows.append(matches.iloc[0])

    moisture_grid = np.linspace(0.0, 60.0, 61)
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    colors = ["#1B4965", "#8E44AD", "#2A9D8F", "#E76F51", "#6C757D"]

    sim_curves = []
    for row, color in zip(selected_rows, colors):
        X_one = pd.DataFrame([row[features].to_dict()])
        hhv_pred_db = float(pipe.predict(X_one)[0])
        h_db = float(row["H"])
        lhv_db_val = calculate_lhv_db(hhv_pred_db, h_db)
        lhv_ar_curve = calculate_lhv_ar(hhv_pred_db, h_db, moisture_grid)

        label = f"{row['Material']} ({row['Category']}) | HHV_db={hhv_pred_db:.2f}, LHV_db={lhv_db_val:.2f} MJ/kg"
        ax.plot(moisture_grid, lhv_ar_curve, linewidth=2.3, color=color, label=label)
        ax.scatter([0.0, 20.0, 40.0], calculate_lhv_ar(hhv_pred_db, h_db, np.array([0.0, 20.0, 40.0])), color=color, s=36, zorder=4)

        sim_curves.append(
            {
                "material": str(row["Material"]),
                "category": str(row["Category"]),
                "actual_hhv_db": round(float(row["HHV"]), 2),
                "pred_hhv_db": round(hhv_pred_db, 2),
                "h_db": round(h_db, 2),
                "lhv_db": round(float(lhv_db_val), 2),
                "lhv_ar_M20": round(float(calculate_lhv_ar(hhv_pred_db, h_db, 20.0)), 2),
                "lhv_ar_M40": round(float(calculate_lhv_ar(hhv_pred_db, h_db, 40.0)), 2),
            }
        )

    ax.axhline(0.0, color="#111827", linestyle=":", linewidth=1.1)
    ax.axvspan(10, 25, color="#FEF3C7", alpha=0.45, label="Zona Operasi Tipikal Gasifikasi Biomassa (M = 10–25%)")
    ax.set_xlabel("Kadar Air Biomassa As-Received, Moisture M (wt% ar)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Lower Heating Value, LHV_ar (MJ/kg ar)", fontsize=11.5, fontweight="bold")
    ax.set_title(
        "Simulasi Termodinamika Penurunan LHV_ar terhadap Kadar Air (Moisture, 0–60%)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, 60)
    ax.legend(loc="upper right", frameon=True, fontsize=9.0, facecolor="white", framealpha=0.95)
    sns.despine(ax=ax)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return sim_curves


def main() -> None:
    df = pd.read_csv(CLEAN_DATA_PATH)
    comp_df = pd.read_csv(COMPARISON_CSV_PATH)
    pipe = joblib.load(BEST_MODEL_PATH)

    df_train, df_test = train_test_split(df, test_size=0.20, random_state=42)
    df_test = df_test.reset_index(drop=True)

    features = list(pipe.feature_names_in_)
    y_pred_ml = pipe.predict(df_test[features])
    y_pred_cp = channiwala_parikh_hhv(
        df_test["C"].to_numpy(),
        df_test["H"].to_numpy(),
        df_test["S"].to_numpy(),
        df_test["O"].to_numpy(),
        df_test["N"].to_numpy(),
        df_test["Ash"].to_numpy(),
    )

    parity_path = FIGURES_DIR / "parity_actual_vs_predicted.png"
    bar_path = FIGURES_DIR / "model_comparison_bar.png"
    lhv_path = FIGURES_DIR / "lhv_moisture_simulation.png"

    plot_parity_comparison(df_test, y_pred_ml, y_pred_cp, "Ridge Regression (Skenario C)", parity_path)
    plot_model_comparison_bars(comp_df, bar_path)
    sim_curves = plot_lhv_moisture_simulation(df, pipe, lhv_path)

    # Extract exact Ridge linear equation in original feature units for interactive simulator
    scaler = pipe.named_steps["scaler"]
    ridge = pipe.named_steps["model"]
    raw_weights = ridge.coef_ / scaler.scale_
    raw_intercept = float(ridge.intercept_ - np.sum(ridge.coef_ * scaler.mean_ / scaler.scale_))

    test_points = []
    for idx, row in df_test.iterrows():
        test_points.append(
            {
                "no": int(row["No"]),
                "material": str(row["Material"]),
                "category": str(row["Category"]),
                "actual": round(float(row["HHV"]), 2),
                "ml_pred": round(float(y_pred_ml[idx]), 2),
                "cp_pred": round(float(y_pred_cp[idx]), 2),
                "C": float(row["C"]),
                "H": float(row["H"]),
                "O": float(row["O"]),
                "N": float(row["N"]),
                "S": float(row["S"]),
                "FC": float(row["FC"]),
                "VM": float(row["VM"]),
                "Ash": float(row["Ash"]),
            }
        )

    export_payload = {
        "best_model_equation": {
            "features": features,
            "weights": {f: round(float(w), 6) for f, w in zip(features, raw_weights)},
            "intercept": round(raw_intercept, 6),
        },
        "lhv_simulation_samples": sim_curves,
        "test_points": test_points,
    }
    SIM_EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SIM_EXPORT_PATH.write_text(json.dumps(export_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[SIMULASI SELESAI]")
    print(f"  1. {parity_path}")
    print(f"  2. {bar_path}")
    print(f"  3. {lhv_path}")
    print(f"  4. {SIM_EXPORT_PATH}")
    print("\n[HASIL SIMULASI LHV PADA 5 SAMPEL BIOMASSA NYATA]")
    print(pd.DataFrame(sim_curves).to_string(index=False))


if __name__ == "__main__":
    main()
