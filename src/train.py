"""Stage 2: Multi-Scenario Machine Learning Modeling & Chemical Engineering Evaluation.

Trains and evaluates regression algorithms on data/biomass_clean.csv across 3 feature
scenarios (A: Proximate, B: Ultimate, C: Combined Proximate + Ultimate) using an 80/20
Train/Test split (random_state=42) and 5-Fold Cross-Validation, benchmarks against the
Channiwala-Parikh (2002) empirical correlation, demonstrates LHV derivation via
src/thermo.py, saves outputs/metrics/model_comparison.csv, and persists the best
preprocessing + model pipelines (.joblib) to models/.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.thermo import calculate_lhv_ar, calculate_lhv_db, channiwala_parikh_hhv

CLEAN_DATA_PATH = ROOT_DIR / "data" / "biomass_clean.csv"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"
MODELS_DIR = ROOT_DIR / "models"
COMPARISON_CSV_PATH = METRICS_DIR / "model_comparison.csv"
METADATA_JSON_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

PROXIMATE_FEATURES = ["FC", "VM", "Ash"]
ULTIMATE_FEATURES = ["C", "H", "O", "N", "S"]
COMBINED_FEATURES = PROXIMATE_FEATURES + ULTIMATE_FEATURES
CHANNIWALA_REQUIRED = ["C", "H", "S", "O", "N", "Ash"]
TARGET_COL = "HHV"


def compute_regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute R2, RMSE, and MAE."""
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def detect_available_scenarios(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Determine available feature scenarios from columns present in dataset."""
    has_prox = all(col in df.columns for col in PROXIMATE_FEATURES)
    has_ult = all(col in df.columns for col in ULTIMATE_FEATURES)

    scenarios: dict[str, dict[str, Any]] = {}
    if has_prox and has_ult:
        print("[SKENARIO] Kolom Proksimat (FC, VM, Ash) DAN Ultimat (C, H, O, N, S) lengkap tersedia.")
        print("           Menjalankan ketiga skenario eksperimen (A, B, dan C).")
        scenarios["Skenario A (Proksimat)"] = {
            "code": "A_proximate",
            "features": PROXIMATE_FEATURES,
        }
        scenarios["Skenario B (Ultimat)"] = {
            "code": "B_ultimate",
            "features": ULTIMATE_FEATURES,
        }
        scenarios["Skenario C (Gabungan)"] = {
            "code": "C_combined",
            "features": COMBINED_FEATURES,
        }
    elif has_prox:
        print("[SKENARIO] Hanya kolom Proksimat yang tersedia. Fokus pada Skenario A.")
        scenarios["Skenario A (Proksimat)"] = {
            "code": "A_proximate",
            "features": PROXIMATE_FEATURES,
        }
    elif has_ult:
        print("[SKENARIO] Hanya kolom Ultimat yang tersedia. Fokus pada Skenario B.")
        scenarios["Skenario B (Ultimat)"] = {
            "code": "B_ultimate",
            "features": ULTIMATE_FEATURES,
        }
    else:
        raise ValueError("Dataset tidak memiliki set fitur Proksimat maupun Ultimat yang lengkap.")

    return scenarios


def build_model_specs() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Define regression estimators and compact regularization/tuning grids for 5-Fold CV."""
    return {
        "Linear Regression": (
            LinearRegression(),
            {},
        ),
        "Ridge Regression": (
            Ridge(random_state=RANDOM_STATE),
            {"model__alpha": [0.1, 1.0, 10.0, 50.0]},
        ),
        "SVR (RBF)": (
            SVR(kernel="rbf"),
            {
                "model__C": [2.0, 10.0, 30.0],
                "model__epsilon": [0.05, 0.15],
                "model__gamma": ["scale"],
            },
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 8, 12],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        "XGBoost": (
            XGBRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1,
                objective="reg:squarederror",
                subsample=0.85,
                colsample_bytree=0.85,
            ),
            {
                "model__n_estimators": [150, 300],
                "model__learning_rate": [0.03, 0.08],
                "model__max_depth": [3, 4],
                "model__reg_lambda": [1.0, 5.0],
            },
        ),
        "LightGBM": (
            LGBMRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbose=-1,
                subsample=0.85,
                colsample_bytree=0.85,
            ),
            {
                "model__n_estimators": [150, 300],
                "model__learning_rate": [0.03, 0.08],
                "model__num_leaves": [7, 15],
                "model__min_child_samples": [5, 10],
                "model__reg_lambda": [1.0, 5.0],
            },
        ),
    }


def make_preprocessing_pipeline(estimator: Any) -> Pipeline:
    """Wrap estimator in a pandas-preserving median imputer + standard scaler pipeline."""
    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    scaler = StandardScaler().set_output(transform="pandas")
    return Pipeline(
        steps=[
            ("imputer", imputer),
            ("scaler", scaler),
            ("model", estimator),
        ]
    )


def evaluate_channiwala_parikh_baseline(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    kf: KFold,
) -> dict[str, Any]:
    """Evaluate Channiwala & Parikh (2002) empirical correlation across 5-Fold CV and Test set."""
    cv_r2, cv_rmse, cv_mae = [], [], []
    for _, val_idx in kf.split(df_train):
        fold_df = df_train.iloc[val_idx]
        y_val = fold_df[TARGET_COL].to_numpy()
        y_hat = channiwala_parikh_hhv(
            c_db=fold_df["C"].to_numpy(),
            h_db=fold_df["H"].to_numpy(),
            s_db=fold_df["S"].to_numpy(),
            o_db=fold_df["O"].to_numpy(),
            n_db=fold_df["N"].to_numpy(),
            ash_db=fold_df["Ash"].to_numpy(),
        )
        m = compute_regression_metrics(y_val, y_hat)
        cv_r2.append(m["R2"])
        cv_rmse.append(m["RMSE"])
        cv_mae.append(m["MAE"])

    train_pred = channiwala_parikh_hhv(
        c_db=df_train["C"].to_numpy(),
        h_db=df_train["H"].to_numpy(),
        s_db=df_train["S"].to_numpy(),
        o_db=df_train["O"].to_numpy(),
        n_db=df_train["N"].to_numpy(),
        ash_db=df_train["Ash"].to_numpy(),
    )
    test_pred = channiwala_parikh_hhv(
        c_db=df_test["C"].to_numpy(),
        h_db=df_test["H"].to_numpy(),
        s_db=df_test["S"].to_numpy(),
        o_db=df_test["O"].to_numpy(),
        n_db=df_test["N"].to_numpy(),
        ash_db=df_test["Ash"].to_numpy(),
    )

    train_m = compute_regression_metrics(df_train[TARGET_COL], train_pred)
    test_m = compute_regression_metrics(df_test[TARGET_COL], test_pred)

    return {
        "Scenario": "Baseline Empiris (Teknik Kimia)",
        "Features": ", ".join(CHANNIWALA_REQUIRED),
        "Model": "Channiwala-Parikh (2002)",
        "CV_R2_Mean": round(float(np.mean(cv_r2)), 4),
        "CV_R2_Std": round(float(np.std(cv_r2)), 4),
        "CV_RMSE_Mean": round(float(np.mean(cv_rmse)), 4),
        "CV_RMSE_Std": round(float(np.std(cv_rmse)), 4),
        "CV_MAE_Mean": round(float(np.mean(cv_mae)), 4),
        "CV_MAE_Std": round(float(np.std(cv_mae)), 4),
        "Train_R2": round(train_m["R2"], 4),
        "Train_RMSE": round(train_m["RMSE"], 4),
        "Train_MAE": round(train_m["MAE"], 4),
        "Test_R2": round(test_m["R2"], 4),
        "Test_RMSE": round(test_m["RMSE"], 4),
        "Test_MAE": round(test_m["MAE"], 4),
        "Best_Params": "Persamaan analitik tetap (tanpa fitting)",
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    print("=" * 84)
    print("TAHAP 2: PEMODELAN MACHINE LEARNING, EVALUASI 5-FOLD CV & BASELINE EMPIRIS")
    print("=" * 84)

    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset bersih tidak ditemukan: {CLEAN_DATA_PATH}")

    df = pd.read_csv(CLEAN_DATA_PATH)
    print(f"[DATA] Memuat {CLEAN_DATA_PATH} ({len(df)} baris x {df.shape[1]} kolom)")

    scenarios = detect_available_scenarios(df)

    # 80/20 Train-Test split with random_state=42
    df_train, df_test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    print(
        f"[SPLIT] Train = {len(df_train)} baris ({100*(1-TEST_SIZE):.0f}%) | "
        f"Test = {len(df_test)} baris ({100*TEST_SIZE:.0f}%) | random_state={RANDOM_STATE}"
    )

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    model_specs = build_model_specs()

    results_rows: list[dict[str, Any]] = []
    trained_pipelines: list[dict[str, Any]] = []

    scoring = {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }

    for scenario_name, sc_info in scenarios.items():
        feat_cols: list[str] = sc_info["features"]
        sc_code: str = sc_info["code"]
        print(f"\n--- Melatih {scenario_name} | Fitur: {feat_cols} ---")

        X_train = df_train[feat_cols]
        y_train = df_train[TARGET_COL]
        X_test = df_test[feat_cols]
        y_test = df_test[TARGET_COL]

        for model_name, (estimator, param_grid) in model_specs.items():
            pipe = make_preprocessing_pipeline(estimator)
            grid = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid or {},
                scoring=scoring,
                refit="rmse",
                cv=kf,
                n_jobs=1,
            )
            grid.fit(X_train, y_train)

            best_idx = grid.best_index_
            cv_res = grid.cv_results_
            best_pipe: Pipeline = grid.best_estimator_

            cv_r2_mean = float(cv_res["mean_test_r2"][best_idx])
            cv_r2_std = float(cv_res["std_test_r2"][best_idx])
            cv_rmse_mean = float(-cv_res["mean_test_rmse"][best_idx])
            cv_rmse_std = float(cv_res["std_test_rmse"][best_idx])
            cv_mae_mean = float(-cv_res["mean_test_mae"][best_idx])
            cv_mae_std = float(cv_res["std_test_mae"][best_idx])

            train_pred = best_pipe.predict(X_train)
            test_pred = best_pipe.predict(X_test)
            train_m = compute_regression_metrics(y_train, train_pred)
            test_m = compute_regression_metrics(y_test, test_pred)

            clean_params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}

            row_record = {
                "Scenario": scenario_name,
                "Features": ", ".join(feat_cols),
                "Model": model_name,
                "CV_R2_Mean": round(cv_r2_mean, 4),
                "CV_R2_Std": round(cv_r2_std, 4),
                "CV_RMSE_Mean": round(cv_rmse_mean, 4),
                "CV_RMSE_Std": round(cv_rmse_std, 4),
                "CV_MAE_Mean": round(cv_mae_mean, 4),
                "CV_MAE_Std": round(cv_mae_std, 4),
                "Train_R2": round(train_m["R2"], 4),
                "Train_RMSE": round(train_m["RMSE"], 4),
                "Train_MAE": round(train_m["MAE"], 4),
                "Test_R2": round(test_m["R2"], 4),
                "Test_RMSE": round(test_m["RMSE"], 4),
                "Test_MAE": round(test_m["MAE"], 4),
                "Best_Params": json.dumps(clean_params) if clean_params else "default",
            }
            results_rows.append(row_record)
            trained_pipelines.append(
                {
                    "scenario_name": scenario_name,
                    "scenario_code": sc_code,
                    "features": feat_cols,
                    "model_name": model_name,
                    "pipeline": best_pipe,
                    "metrics": row_record,
                    "best_params": clean_params,
                }
            )
            print(
                f"  {model_name:18s} | CV R2={cv_r2_mean:.4f} (±{cv_r2_std:.4f}), CV RMSE={cv_rmse_mean:.4f} | "
                f"Test R2={test_m['R2']:.4f}, Test RMSE={test_m['RMSE']:.4f}, Test MAE={test_m['MAE']:.4f}"
            )

    # 4. Evaluate Channiwala-Parikh (2002) baseline if C, H, S, O, N, Ash exist
    baseline_record: dict[str, Any] | None = None
    if all(col in df.columns for col in CHANNIWALA_REQUIRED):
        baseline_record = evaluate_channiwala_parikh_baseline(df_train, df_test, kf)
        results_rows.append(baseline_record)
        print("\n--- Baseline Empiris Teknik Kimia ---")
        print(
            f"  Channiwala-Parikh  | CV R2={baseline_record['CV_R2_Mean']:.4f}, CV RMSE={baseline_record['CV_RMSE_Mean']:.4f} | "
            f"Test R2={baseline_record['Test_R2']:.4f}, Test RMSE={baseline_record['Test_RMSE']:.4f}, "
            f"Test MAE={baseline_record['Test_MAE']:.4f}"
        )

    # 5. Save model comparison CSV sorted by Test_RMSE ascending (and CV_RMSE_Mean tie-breaker)
    comparison_df = pd.DataFrame(results_rows).sort_values(
        by=["Test_RMSE", "CV_RMSE_Mean"],
        ascending=[True, True],
    ).reset_index(drop=True)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False, encoding="utf-8")
    print(f"\n[OUTPUT] Tabel perbandingan model disimpan ke: {COMPARISON_CSV_PATH}")

    # 6. Select & persist best ML pipelines (.joblib)
    # Selection criterion: primary lowest 5-Fold CV RMSE (principled generalization estimate without test leakage);
    # also record top Test performer if different.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    best_overall_cv = min(trained_pipelines, key=lambda x: x["metrics"]["CV_RMSE_Mean"])
    best_overall_test = min(trained_pipelines, key=lambda x: x["metrics"]["Test_RMSE"])

    # Save overall best pipeline (selected via 5-Fold CV RMSE)
    best_model_path = MODELS_DIR / "best_hhv_model.joblib"
    joblib.dump(best_overall_cv["pipeline"], best_model_path)

    # Save best pipeline per scenario for flexible inference (Proximate-only, Ultimate-only, Combined)
    per_scenario_saved: dict[str, Any] = {}
    for sc_name, sc_info in scenarios.items():
        sc_code = sc_info["code"]
        sc_candidates = [p for p in trained_pipelines if p["scenario_code"] == sc_code]
        best_sc = min(sc_candidates, key=lambda x: x["metrics"]["CV_RMSE_Mean"])
        sc_path = MODELS_DIR / f"best_model_{sc_code}.joblib"
        joblib.dump(best_sc["pipeline"], sc_path)
        per_scenario_saved[sc_code] = {
            "scenario_name": sc_name,
            "model_name": best_sc["model_name"],
            "features": best_sc["features"],
            "joblib_path": sc_path.relative_to(ROOT_DIR).as_posix(),
            "cv_r2": best_sc["metrics"]["CV_R2_Mean"],
            "cv_rmse": best_sc["metrics"]["CV_RMSE_Mean"],
            "test_r2": best_sc["metrics"]["Test_R2"],
            "test_rmse": best_sc["metrics"]["Test_RMSE"],
            "test_mae": best_sc["metrics"]["Test_MAE"],
            "best_params": best_sc["best_params"],
        }

    # 7. Verify thermodynamic LHV derivation on a sample test prediction
    sample_row = df_test.iloc[0]
    sample_X = df_test.iloc[[0]][best_overall_cv["features"]]
    pred_hhv_db = float(best_overall_cv["pipeline"].predict(sample_X)[0])
    sample_h_db = float(sample_row["H"]) if "H" in sample_row else 6.0
    demo_moisture = 15.0
    pred_lhv_db = calculate_lhv_db(hhv_db=pred_hhv_db, h_db=sample_h_db)
    pred_lhv_ar = calculate_lhv_ar(hhv_db=pred_hhv_db, h_db=sample_h_db, moisture_ar=demo_moisture)

    metadata = {
        "random_state": RANDOM_STATE,
        "train_rows": int(len(df_train)),
        "test_rows": int(len(df_test)),
        "cv_folds": N_SPLITS,
        "selection_criterion": "Lowest 5-Fold Cross-Validation RMSE (CV_RMSE_Mean)",
        "best_overall_model": {
            "model_name": best_overall_cv["model_name"],
            "scenario_name": best_overall_cv["scenario_name"],
            "scenario_code": best_overall_cv["scenario_code"],
            "features": best_overall_cv["features"],
            "best_params": best_overall_cv["best_params"],
            "joblib_path": best_model_path.relative_to(ROOT_DIR).as_posix(),
            "metrics": best_overall_cv["metrics"],
        },
        "lowest_test_rmse_model": {
            "model_name": best_overall_test["model_name"],
            "scenario_name": best_overall_test["scenario_name"],
            "metrics": best_overall_test["metrics"],
        },
        "best_per_scenario": per_scenario_saved,
        "channiwala_parikh_baseline": baseline_record,
        "thermo_lhv_verification_sample": {
            "material": str(sample_row.get("Material", "Sample_0")),
            "actual_HHV_db": float(sample_row[TARGET_COL]),
            "predicted_HHV_db": round(pred_hhv_db, 4),
            "H_db_wt_pct": sample_h_db,
            "derived_LHV_db_M0": round(pred_lhv_db, 4),
            "derived_LHV_ar_M15": round(pred_lhv_ar, 4),
        },
    }

    with METADATA_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n[MODEL TERBAIK - 5-FOLD CV]")
    print(f"  Model    : {best_overall_cv['model_name']} ({best_overall_cv['scenario_name']})")
    print(f"  Fitur    : {best_overall_cv['features']}")
    print(
        f"  Skor CV  : R2 = {best_overall_cv['metrics']['CV_R2_Mean']:.4f} | "
        f"RMSE = {best_overall_cv['metrics']['CV_RMSE_Mean']:.4f} MJ/kg | "
        f"MAE = {best_overall_cv['metrics']['CV_MAE_Mean']:.4f} MJ/kg"
    )
    print(
        f"  Skor Test: R2 = {best_overall_cv['metrics']['Test_R2']:.4f} | "
        f"RMSE = {best_overall_cv['metrics']['Test_RMSE']:.4f} MJ/kg | "
        f"MAE = {best_overall_cv['metrics']['Test_MAE']:.4f} MJ/kg"
    )
    print(f"  Disimpan : {best_model_path}")
    print(f"  Metadata : {METADATA_JSON_PATH}")

    print("\n[VERIFIKASI TERMODINAMIKA LHV (src/thermo.py)]")
    print(
        f"  Sampel Uji '{metadata['thermo_lhv_verification_sample']['material']}' (H_db = {sample_h_db:.2f}%): "
        f"HHV_db prediksi = {pred_hhv_db:.2f} MJ/kg -> "
        f"LHV_db (M=0%) = {pred_lhv_db:.2f} MJ/kg | "
        f"LHV_ar (M={demo_moisture:.0f}%) = {pred_lhv_ar:.2f} MJ/kg"
    )

    print("\n" + "=" * 84)
    print("TABEL PERBANDINGAN SKOR SEMUA MODEL (DIURUTKAN BERDASARKAN TEST RMSE TERENDAH)")
    print("=" * 84)
    display_cols = [
        "Scenario",
        "Model",
        "CV_R2_Mean",
        "CV_RMSE_Mean",
        "CV_MAE_Mean",
        "Test_R2",
        "Test_RMSE",
        "Test_MAE",
    ]
    print(comparison_df[display_cols].to_string(index=False))
    print("=" * 84)


if __name__ == "__main__":
    main()
