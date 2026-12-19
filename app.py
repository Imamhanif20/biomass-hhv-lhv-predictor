"""Biomass WTE Heating Value Calculator — Interactive Streamlit Web Application.

Stage 4 deployment of the Biomass HHV & LHV Machine Learning Project:
- Interactive sidebar sliders/numeric inputs for Proximate (FC, VM, Ash) & Ultimate
  (C, H, O, N, S) dry-basis composition + Moisture (M wt% ar).
- Live chemical mass-balance validation with automatic warning & one-click
  "Normalisasi ke 100%" button.
- Real-time predictions via st.metric:
  * Predicted HHV (dry basis, MJ/kg) from best saved ML pipeline (.joblib)
  * Predicted LHV (as-received & dry basis, MJ/kg) via src/thermo.py
  * Empirical baseline comparison against Channiwala-Parikh (2002) + % difference
- Live thermodynamic LHV vs Moisture curve & individual sample SHAP contribution plot.
- Tab 2 ("Performa Model & Analisis SHAP") displaying model_comparison.csv and
  publication-grade 300 DPI Parity, Residual, Model Comparison, and SHAP figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.thermo import (
    calculate_lhv_ar,
    calculate_lhv_db,
    channiwala_parikh_hhv,
    hhv_db_to_ar,
)

st.set_page_config(
    page_title="Biomass WTE Heating Value Calculator",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BEST_MODEL_PATH = ROOT_DIR / "models" / "best_hhv_model.joblib"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "biomass_clean.csv"
COMPARISON_CSV_PATH = ROOT_DIR / "outputs" / "metrics" / "model_comparison.csv"
SHAP_CSV_PATH = ROOT_DIR / "outputs" / "metrics" / "shap_feature_importance.csv"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

FEATURE_MAX_BOUNDS = {
    "FC": 100.0,
    "VM": 100.0,
    "Ash": 100.0,
    "C": 100.0,
    "H": 30.0,
    "O": 100.0,
    "N": 30.0,
    "S": 15.0,
}

BIOMASS_PRESETS: dict[str, dict[str, float]] = {
    "Douglass fir (Kayu / Softwood)": {
        "FC": 25.80, "VM": 73.00, "Ash": 1.20,
        "C": 56.20, "H": 5.90, "O": 36.70, "N": 0.00, "S": 0.00, "M": 12.0,
    },
    "Alfalfa Stem (Rumput / Herba)": {
        "FC": 15.81, "VM": 78.92, "Ash": 5.27,
        "C": 47.17, "H": 6.00, "O": 38.19, "N": 2.68, "S": 0.20, "M": 15.0,
    },
    "Walnut shell (Cangkang Kenari)": {
        "FC": 21.16, "VM": 78.28, "Ash": 0.56,
        "C": 49.98, "H": 5.71, "O": 43.35, "N": 0.21, "S": 0.01, "M": 10.0,
    },
    "Sugarcane bagasse (Ampas Tebu)": {
        "FC": 14.88, "VM": 83.82, "Ash": 1.30,
        "C": 47.31, "H": 6.15, "O": 45.99, "N": 0.45, "S": 0.10, "M": 20.0,
    },
    "Rice husk (Sekam Padi)": {
        "FC": 14.00, "VM": 72.00, "Ash": 14.00,
        "C": 40.00, "H": 5.60, "O": 39.53, "N": 0.08, "S": 0.01, "M": 14.0,
    },
    "Cattle manure, fresh (Kotoran Ternak)": {
        "FC": 4.56, "VM": 53.10, "Ash": 42.34,
        "C": 29.15, "H": 3.55, "O": 20.75, "N": 2.25, "S": 0.61, "M": 35.0,
    },
}


@st.cache_resource
def load_model_and_explainer() -> tuple[Any, dict[str, Any], Any, pd.DataFrame]:
    """Load trained joblib pipeline, metadata, dataset, and initialized SHAP explainer."""
    pipe = joblib.load(BEST_MODEL_PATH)
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    df_clean = pd.read_csv(CLEAN_DATA_PATH)

    features = list(pipe.feature_names_in_)
    X_bg_scaled = pipe[:-1].transform(df_clean[features])
    estimator = pipe.named_steps["model"]
    cls_name = estimator.__class__.__name__.lower()

    if any(k in cls_name for k in ("linear", "ridge", "lasso")):
        masker = shap.maskers.Independent(X_bg_scaled, max_samples=len(X_bg_scaled))
        explainer = shap.LinearExplainer(estimator, masker)
    elif any(k in cls_name for k in ("forest", "xgb", "lgbm", "tree", "boost")):
        explainer = shap.TreeExplainer(estimator)
    else:
        masker = shap.maskers.Independent(X_bg_scaled, max_samples=len(X_bg_scaled))
        explainer = shap.Explainer(estimator.predict, masker)

    return pipe, meta, explainer, df_clean


@st.cache_data
def load_comparison_table() -> pd.DataFrame:
    return pd.read_csv(COMPARISON_CSV_PATH)


def init_session_state() -> None:
    """Initialize default biomass composition values in st.session_state."""
    default_preset = "Douglass fir (Kayu / Softwood)"
    if "preset_select" not in st.session_state:
        st.session_state["preset_select"] = default_preset
    defaults = BIOMASS_PRESETS[default_preset]
    for key, val in defaults.items():
        state_key = f"in_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = float(val)


def apply_preset_callback() -> None:
    """Update all composition inputs when user chooses a preset sample."""
    chosen = st.session_state.get("preset_select")
    if chosen in BIOMASS_PRESETS:
        for key, val in BIOMASS_PRESETS[chosen].items():
            st.session_state[f"in_{key}"] = float(val)


def normalize_to_100_callback() -> None:
    """Stoichiometrically normalize Proximate (FC+VM+Ash=100%) and Ultimate (CHONS+Ash=100%)."""
    fc = float(st.session_state["in_FC"])
    vm = float(st.session_state["in_VM"])
    ash = float(st.session_state["in_Ash"])

    prox_sum = fc + vm + ash
    if prox_sum > 0:
        fc_new = round(fc * 100.0 / prox_sum, 2)
        ash_new = round(ash * 100.0 / prox_sum, 2)
        vm_new = round(100.0 - fc_new - ash_new, 2)
        if vm_new < 0:
            vm_new = 0.0
            fc_new = round(100.0 - ash_new, 2)
    else:
        fc_new, vm_new, ash_new = 18.0, 77.0, 5.0

    st.session_state["in_FC"] = float(np.clip(fc_new, 0.0, FEATURE_MAX_BOUNDS["FC"]))
    st.session_state["in_VM"] = float(np.clip(vm_new, 0.0, FEATURE_MAX_BOUNDS["VM"]))
    st.session_state["in_Ash"] = float(np.clip(ash_new, 0.0, FEATURE_MAX_BOUNDS["Ash"]))

    # Normalize organic ultimate elements (C, H, O, N, S) so C+H+O+N+S = 100 - Ash_new
    organic_target = max(0.0, round(100.0 - st.session_state["in_Ash"], 2))
    c_val = float(st.session_state["in_C"])
    h_val = float(st.session_state["in_H"])
    o_val = float(st.session_state["in_O"])
    n_val = float(st.session_state["in_N"])
    s_val = float(st.session_state["in_S"])
    ult_org_sum = c_val + h_val + o_val + n_val + s_val

    if organic_target == 0.0:
        c_n = h_n = o_n = n_n = s_n = 0.0
    elif ult_org_sum > 0:
        factor = organic_target / ult_org_sum
        h_n = float(np.clip(round(h_val * factor, 2), 0.0, FEATURE_MAX_BOUNDS["H"]))
        n_n = float(np.clip(round(n_val * factor, 2), 0.0, FEATURE_MAX_BOUNDS["N"]))
        s_n = float(np.clip(round(s_val * factor, 2), 0.0, FEATURE_MAX_BOUNDS["S"]))
        c_n = float(np.clip(round(c_val * factor, 2), 0.0, FEATURE_MAX_BOUNDS["C"]))
        o_n = round(organic_target - (c_n + h_n + n_n + s_n), 2)
        if o_n < 0.0:
            c_n = max(0.0, round(c_n + o_n, 2))
            o_n = 0.0
        o_n = float(np.clip(o_n, 0.0, FEATURE_MAX_BOUNDS["O"]))
    else:
        c_n = round(0.50 * organic_target, 2)
        h_n = min(FEATURE_MAX_BOUNDS["H"], round(0.06 * organic_target, 2))
        o_n = round(organic_target - c_n - h_n, 2)
        n_n, s_n = 0.0, 0.0

    st.session_state["in_C"] = float(c_n)
    st.session_state["in_H"] = float(h_n)
    st.session_state["in_O"] = float(o_n)
    st.session_state["in_N"] = float(n_n)
    st.session_state["in_S"] = float(s_n)


def build_live_charts(
    hhv_ml_db: float,
    h_db: float,
    m_ar: float,
    shap_vals: np.ndarray,
    base_val: float,
    feature_names: list[str],
    input_dict: dict[str, float],
) -> tuple[plt.Figure, plt.Figure]:
    """Build two compact live matplotlib figures: LHV vs Moisture curve & Local SHAP waterfall bar."""
    # 1. Thermodynamic LHV_ar & HHV_ar vs Moisture curve
    m_grid = np.linspace(0.0, 75.0, 76)
    lhv_curve = calculate_lhv_ar(hhv_ml_db, h_db, m_grid)
    hhv_curve = hhv_db_to_ar(hhv_ml_db, m_grid)
    cur_lhv_ar = calculate_lhv_ar(hhv_ml_db, h_db, m_ar)
    cur_hhv_ar = hhv_db_to_ar(hhv_ml_db, m_ar)

    fig_lhv, ax1 = plt.subplots(figsize=(6.2, 4.0))
    ax1.axvspan(10, 25, color="#FEF3C7", alpha=0.55, label="Zona Gasifikasi Tipikal (10–25%)")
    ax1.plot(m_grid, hhv_curve, linestyle="--", color="#6B7280", linewidth=1.7, label="HHV_ar (MJ/kg)")
    ax1.plot(m_grid, lhv_curve, color="#1D6FA5", linewidth=2.4, label="LHV_ar (MJ/kg)")
    ax1.axvline(m_ar, color="#DC2626", linestyle=":", linewidth=1.4)
    ax1.scatter([m_ar], [cur_hhv_ar], color="#6B7280", s=42, zorder=4)
    ax1.scatter(
        [m_ar],
        [cur_lhv_ar],
        color="#DC2626",
        s=68,
        zorder=5,
        label=f"Titik Operasi (M={m_ar:.1f}% → LHV={cur_lhv_ar:.2f} MJ/kg)",
    )
    ax1.axhline(0.0, color="#111827", linewidth=0.8)
    ax1.set_xlim(0, 75)
    ax1.set_xlabel("Kadar Air / Moisture, M (wt% ar)", fontweight="bold")
    ax1.set_ylabel("Nilai Kalor (MJ/kg, as-received)", fontweight="bold")
    ax1.set_title("Simulasi Penurunan Nilai Kalor terhadap Moisture", fontweight="bold", fontsize=11)
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)
    fig_lhv.tight_layout()

    # 2. Local SHAP contribution bar chart for current input
    order = np.argsort(np.abs(shap_vals))[::-1]
    sorted_feats = [f"{feature_names[i]} ({input_dict[feature_names[i]]:.2f}%)" for i in order]
    sorted_sv = [float(shap_vals[i]) for i in order]
    bar_cols = ["#1D6FA5" if v >= 0 else "#D9534F" for v in sorted_sv]

    fig_shap, ax2 = plt.subplots(figsize=(6.2, 4.0))
    y_pos = np.arange(len(sorted_feats))
    ax2.barh(y_pos, sorted_sv, color=bar_cols, height=0.62, alpha=0.9)
    ax2.axvline(0.0, color="#111827", linewidth=1.0)

    max_span = max(0.5, max(abs(v) for v in sorted_sv))
    ax2.set_xlim(-max_span * 1.32, max_span * 1.32)
    for idx, val in enumerate(sorted_sv):
        offset = 0.03 * max_span if val >= 0 else -0.03 * max_span
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=8.6)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sorted_feats, fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlabel(f"Kontribusi SHAP (MJ/kg) dari Base Value ({base_val:.2f} MJ/kg)", fontweight="bold")
    ax2.set_title("Penjelasan SHAP Lokal untuk Input Biomassa Saat Ini", fontweight="bold", fontsize=11)
    ax2.grid(True, axis="x", alpha=0.35)
    fig_shap.tight_layout()

    return fig_lhv, fig_shap


def main() -> None:
    init_session_state()
    pipe, meta, explainer, df_clean = load_model_and_explainer()
    features: list[str] = list(pipe.feature_names_in_)

    best_info = meta.get("best_overall_model", {})
    best_model_name = best_info.get("model_name", "Ridge Regression")
    best_scenario_name = best_info.get("scenario_name", "Skenario C (Gabungan)")

    # ------------------------------------------------------------------
    # Sidebar: Preset + Composition Sliders + Moisture + Normalize Button
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚗️ Input Komposisi Biomassa")
        st.selectbox(
            "Pilih Preset Sampel Referensi",
            options=list(BIOMASS_PRESETS.keys()),
            key="preset_select",
            on_change=apply_preset_callback,
            help="Memuat komposisi sampel biomassa nyata dari dataset bersih.",
        )

        st.button(
            "⚖️ Normalisasi ke 100%",
            on_click=normalize_to_100_callback,
            type="primary",
            width="stretch",
            help="Menyesuaikan FC+VM+Ash = 100% dan C+H+O+N+S+Ash = 100% secara proporsional (dry basis).",
        )

        st.divider()
        st.subheader("1. Analisis Proksimat (wt% db)")
        fc_in = st.slider("Fixed Carbon — FC (wt%)", 0.0, FEATURE_MAX_BOUNDS["FC"], step=0.01, format="%.2f", key="in_FC")
        vm_in = st.slider("Volatile Matter — VM (wt%)", 0.0, FEATURE_MAX_BOUNDS["VM"], step=0.01, format="%.2f", key="in_VM")
        ash_in = st.slider("Ash / Kadar Abu (wt%)", 0.0, FEATURE_MAX_BOUNDS["Ash"], step=0.01, format="%.2f", key="in_Ash")

        st.divider()
        st.subheader("2. Analisis Ultimat (wt% db)")
        c_in = st.slider("Karbon — C (wt%)", 0.0, FEATURE_MAX_BOUNDS["C"], step=0.01, format="%.2f", key="in_C")
        h_in = st.slider("Hidrogen — H (wt%)", 0.0, FEATURE_MAX_BOUNDS["H"], step=0.01, format="%.2f", key="in_H")
        o_in = st.slider("Oksigen — O (wt%)", 0.0, FEATURE_MAX_BOUNDS["O"], step=0.01, format="%.2f", key="in_O")
        n_in = st.slider("Nitrogen — N (wt%)", 0.0, FEATURE_MAX_BOUNDS["N"], step=0.01, format="%.2f", key="in_N")
        s_in = st.slider("Sulfur — S (wt%)", 0.0, FEATURE_MAX_BOUNDS["S"], step=0.01, format="%.2f", key="in_S")

        st.divider()
        st.subheader("3. Kadar Air As-Received")
        m_in = st.slider(
            "Moisture — M (wt% ar)",
            min_value=0.0,
            max_value=75.0,
            step=0.5,
            format="%.1f",
            key="in_M",
            help="Kadar air biomassa basah (as-received) untuk perhitungan LHV_ar.",
        )

    # ------------------------------------------------------------------
    # Page Header & Two Main Tabs
    # ------------------------------------------------------------------
    st.title("🔥 Biomass WTE Heating Value Calculator")
    st.caption(
        f"Kalkulator Teknik Kimia (*Waste-to-Energy*) berbasis Machine Learning "
        f"(**{best_model_name} — {best_scenario_name}**) dan Termodinamika Pembakaran."
    )

    tab_calc, tab_perf = st.tabs(
        [
            "🧮 Kalkulator HHV & LHV",
            "Performa Model & Analisis SHAP",
        ]
    )

    # ==================================================================
    # TAB 1: Interactive Calculator, Mass-Balance Check & Live Simulation
    # ==================================================================
    with tab_calc:
        prox_total = round(fc_in + vm_in + ash_in, 2)
        ult_total = round(c_in + h_in + o_in + n_in + s_in + ash_in, 2)
        prox_ok = 99.0 <= prox_total <= 101.0
        ult_ok = 99.0 <= ult_total <= 101.0

        if prox_ok and ult_ok:
            st.success(
                f"✅ **Validasi Neraca Massa Terpenuhi (Dry Basis):** "
                f"Total Proksimat (`FC + VM + Ash`) = **{prox_total:.2f}%** | "
                f"Total Ultimat (`C + H + O + N + S + Ash`) = **{ult_total:.2f}%**"
            )
        else:
            warn_col, btn_col = st.columns([3.4, 1.1])
            with warn_col:
                st.warning(
                    f"⚠️ **Peringatan Neraca Massa Tidak Mendekati 100%!**\n\n"
                    f"- Total Proksimat (`FC + VM + Ash`): **{prox_total:.2f}%** "
                    f"(selisih `{prox_total - 100.0:+.2f}%`)\n"
                    f"- Total Ultimat (`C + H + O + N + S + Ash`): **{ult_total:.2f}%** "
                    f"(selisih `{ult_total - 100.0:+.2f}%`)\n\n"
                    f"Gunakan tombol **Normalisasi ke 100%** agar komposisi stoikiometri basis kering kembali konsisten."
                )
            with btn_col:
                st.write("")
                st.button(
                    "⚖️ Normalisasi ke 100%",
                    key="main_norm_btn",
                    on_click=normalize_to_100_callback,
                    type="primary",
                    width="stretch",
                )

        # Model inference & thermodynamic derivations
        input_record = {
            "FC": fc_in, "VM": vm_in, "Ash": ash_in,
            "C": c_in, "H": h_in, "O": o_in, "N": n_in, "S": s_in,
        }
        X_input = pd.DataFrame([input_record])[features]
        hhv_ml_db = float(pipe.predict(X_input)[0])
        lhv_ml_db = float(calculate_lhv_db(hhv_db=hhv_ml_db, h_db=h_in))
        lhv_ml_ar = float(calculate_lhv_ar(hhv_db=hhv_ml_db, h_db=h_in, moisture_ar=m_in))
        hhv_ml_ar = float(hhv_db_to_ar(hhv_db=hhv_ml_db, moisture_ar=m_in))

        hhv_cp_db = float(
            channiwala_parikh_hhv(
                c_db=c_in, h_db=h_in, s_db=s_in, o_db=o_in, n_db=n_in, ash_db=ash_in
            )
        )
        diff_mj = hhv_ml_db - hhv_cp_db
        diff_pct = (diff_mj / abs(hhv_cp_db) * 100.0) if abs(hhv_cp_db) > 1e-6 else 0.0

        st.subheader("Hasil Prediksi Nilai Kalor Biomassa")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            label="HHV Prediksi ML (db)",
            value=f"{hhv_ml_db:.2f} MJ/kg",
            delta=f"{hhv_ml_db - float(df_clean['HHV'].mean()):+.2f} vs rata-rata",
            help=f"Prediksi Higher Heating Value basis kering oleh model terbaik: {best_model_name} ({best_scenario_name}).",
        )
        m2.metric(
            label=f"LHV As-Received (M={m_in:.1f}%)",
            value=f"{lhv_ml_ar:.2f} MJ/kg",
            delta=f"{lhv_ml_ar - lhv_ml_db:+.2f} MJ/kg vs kering",
            help="Dihitung dengan rumus termodinamika src/thermo.py memperhitungkan penguapan Moisture dan H2O hasil pembakaran H.",
        )
        m3.metric(
            label="Channiwala-Parikh (db)",
            value=f"{hhv_cp_db:.2f} MJ/kg",
            delta=f"ML: {diff_mj:+.2f} ({diff_pct:+.1f}%)",
            delta_color="off",
            help="Perbandingan terhadap persamaan empiris Channiwala & Parikh (2002) pada basis kering beserta selisih persentase (%).",
        )
        m4.metric(
            label="LHV Kering (M=0%)",
            value=f"{lhv_ml_db:.2f} MJ/kg",
            delta=f"HHV_ar: {hhv_ml_ar:.2f} MJ/kg",
            delta_color="off",
            help="Lower Heating Value pada kondisi kering mutlak (M = 0%) serta konversi HHV as-received.",
        )

        # Compute local SHAP explanation for the user's current input
        X_in_scaled = pipe[:-1].transform(X_input)
        sv_local = explainer(X_in_scaled)
        local_vals = np.asarray(sv_local.values[0], dtype=float)
        base_val = float(np.asarray(sv_local.base_values).reshape(-1)[0])

        fig_lhv, fig_shap_local = build_live_charts(
            hhv_ml_db=hhv_ml_db,
            h_db=h_in,
            m_ar=m_in,
            shap_vals=local_vals,
            base_val=base_val,
            feature_names=features,
            input_dict=input_record,
        )

        st.divider()
        c_left, c_right = st.columns(2)
        with c_left:
            st.pyplot(fig_lhv)
            plt.close(fig_lhv)
        with c_right:
            st.pyplot(fig_shap_local)
            plt.close(fig_shap_local)

        with st.expander("📐 Detail Rumus Termodinamika & Ringkasan Input Saat Ini"):
            st.latex(
                r"\text{LHV}_{\text{ar}} = \text{HHV}_{\text{db}}\left(1 - \frac{M}{100}\right) "
                r"- 2.442 \times \left(8.936 \cdot \frac{H_{\text{db}}}{100}\left(1 - \frac{M}{100}\right) + \frac{M}{100}\right)"
            )
            st.latex(
                r"\text{HHV}_{\text{Channiwala-Parikh}} = 0.3491C + 1.1783H + 0.1005S - 0.1034O - 0.0151N - 0.0211\text{Ash}"
            )
            summary_in_df = pd.DataFrame(
                [
                    {
                        **input_record,
                        "Proximate_Total (%)": prox_total,
                        "Ultimate_Total (%)": ult_total,
                        "Moisture_ar (%)": m_in,
                        "HHV_ML_db (MJ/kg)": round(hhv_ml_db, 3),
                        "HHV_CP_db (MJ/kg)": round(hhv_cp_db, 3),
                        "LHV_db (MJ/kg)": round(lhv_ml_db, 3),
                        "LHV_ar (MJ/kg)": round(lhv_ml_ar, 3),
                    }
                ]
            )
            st.dataframe(summary_in_df, hide_index=True)

    # ==================================================================
    # TAB 2: Model Performance Metrics & Global SHAP Analysis
    # ==================================================================
    with tab_perf:
        st.subheader("Perbandingan Metrik Evaluasi Seluruh Model & Baseline Empiris")

        if COMPARISON_CSV_PATH.exists():
            comp_df = load_comparison_table()
            scenarios_avail = list(comp_df["Scenario"].unique())
            selected_scenarios = st.multiselect(
                "Filter Skenario Fitur",
                options=scenarios_avail,
                default=scenarios_avail,
            )
            filtered_comp = comp_df[comp_df["Scenario"].isin(selected_scenarios)].reset_index(drop=True)
            st.dataframe(filtered_comp, hide_index=True)
        else:
            st.error(f"File metrik tidak ditemukan: {COMPARISON_CSV_PATH}")

        st.divider()
        st.subheader("Evaluasi Prediksi vs Aktual & Diagnostik Residual (300 DPI)")
        p_col1, p_col2 = st.columns(2)
        parity_img = FIGURES_DIR / "parity_actual_vs_predicted.png"
        residual_img = FIGURES_DIR / "residual_plot.png"
        if parity_img.exists():
            p_col1.image(str(parity_img), caption="Parity Plot: Model ML Terbaik vs Channiwala-Parikh (2002)", width="stretch")
        if residual_img.exists():
            p_col2.image(str(residual_img), caption="Diagnostik Residual & Uji Bias Sistematis", width="stretch")

        bar_comp_img = FIGURES_DIR / "model_comparison_bar.png"
        if bar_comp_img.exists():
            st.image(str(bar_comp_img), caption="Perbandingan Test RMSE (MJ/kg) dan R² Antar Model", width="stretch")

        st.divider()
        st.subheader("Explainable AI — Analisis SHAP Global pada Model Terbaik (300 DPI)")
        s_col1, s_col2 = st.columns(2)
        shap_bee_img = FIGURES_DIR / "shap_summary_beeswarm.png"
        shap_bar_img = FIGURES_DIR / "shap_feature_importance_bar.png"
        if shap_bee_img.exists():
            s_col1.image(str(shap_bee_img), caption="SHAP Summary Plot (Beeswarm)", width="stretch")
        if shap_bar_img.exists():
            s_col2.image(str(shap_bar_img), caption="SHAP Feature Importance (Mean |SHAP| dalam MJ/kg)", width="stretch")

        if SHAP_CSV_PATH.exists():
            with st.expander("📊 Tabel Kuantitatif Peringkat SHAP Feature Importance"):
                st.dataframe(pd.read_csv(SHAP_CSV_PATH), hide_index=True)

        with st.expander("🌿 Visualisasi Exploratory Data Analysis (EDA) Dataset Bersih (n = 277)"):
            e_col1, e_col2 = st.columns(2)
            box_img = FIGURES_DIR / "hhv_by_category_boxplot.png"
            corr_img = FIGURES_DIR / "correlation_heatmap.png"
            if box_img.exists():
                e_col1.image(str(box_img), caption="Distribusi HHV per Feedstock Category", width="stretch")
            if corr_img.exists():
                e_col2.image(str(corr_img), caption="Correlation Heatmap Variabel Proksimat, Ultimat & HHV", width="stretch")


if __name__ == "__main__":
    main()
