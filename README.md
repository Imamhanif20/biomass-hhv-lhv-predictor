# Biomass Waste-to-Energy (WTE) Heating Value Predictor: HHV & LHV

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-FF4B4B)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Web_App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

An end-to-end **Chemical Engineering & Explainable Machine Learning** pipeline for predicting the **Higher Heating Value (HHV)** and deriving the **Lower Heating Value (LHV)** of heterogeneous lignocellulosic and organic waste biomass across six feedstock categories (*Untreated Wood*, *Husk/Shell/Pit*, *Organic Residue/Product*, *Grass/Plant*, *Straw*, and *Manure*).

---

## 1. Chemical Engineering Background: HHV vs. LHV in Waste-to-Energy

Accurate calorific value estimation is fundamental for sizing gasifiers, combustion boilers, and Waste-to-Energy (WTE) plants:

- **Higher Heating Value ($\text{HHV}$, Gross Calorific Value)**: Total heat released during complete stoichiometric combustion when all product water ($\text{H}_2\text{O}$) is condensed back to the liquid state at $25\ ^\circ\text{C}$, recovering the latent heat of vaporization ($h_{fg} = 2.442\ \text{MJ/kg}$). Bomb calorimetry measures $\text{HHV}$ (typically reported on a dry basis, $\text{HHV}_{\text{db}}$).
- **Lower Heating Value ($\text{LHV}$, Net Calorific Value)**: The actual recoverable thermal energy in industrial reactors where flue gases exit above the condensation dew point of water vapor. Computing $\text{LHV}$ on an *as-received* basis ($\text{LHV}_{\text{ar}}$) requires deducting the latent enthalpy lost both to **free feedstock moisture ($M$)** and **combustion-formed water** from elemental hydrogen ($H_{\text{db}}$).

While laboratory **Proximate Analysis** (`FC`, `VM`, `Ash`) is rapid and inexpensive, **Ultimate Analysis** (`C`, `H`, `O`, `N`, `S`) requires specialized CHNS-O elemental analyzers. This project systematically evaluates ML models across proximate-only, ultimate-only, and combined feature scenarios against classical empirical correlations.

---

## 2. Repository Structure

```text
.
├── data/
│   ├── Supplementary_Table1.docx           # Primary literature compilation (315 raw dry-basis samples)
│   ├── biomass_raw.csv                     # Extracted raw main table (315 rows x 13 columns)
│   └── biomass_clean.csv                   # Mass-balance validated dataset (277 rows x 13 columns)
├── src/
│   ├── __init__.py
│   ├── extract_and_clean.py                # Stage 1: .docx extraction, mass-balance audit & EDA plots
│   ├── thermo.py                           # Thermodynamic LHV_db / LHV_ar & Channiwala-Parikh equations
│   ├── train.py                            # Stage 2: 3-scenario 5-Fold CV training & joblib export
│   ├── evaluate_shap.py                    # Stage 3: Publication 300 DPI plots, residuals & SHAP XAI
│   └── simulate_and_plot.py                # Moisture sensitivity (0-60 wt%) & interactive export
├── models/
│   ├── best_hhv_model.joblib               # Best overall pipeline (Ridge Regression - Scenario C)
│   ├── best_model_A_proximate.joblib       # Best Proximate-only pipeline
│   ├── best_model_B_ultimate.joblib        # Best Ultimate-only pipeline
│   ├── best_model_C_combined.joblib        # Best Combined pipeline
│   └── model_metadata.json                 # Hyperparameters, CV/Test scores & feature schemas
├── outputs/
│   ├── figures/                            # Publication-grade 300 DPI visual artifacts (.png)
│   └── metrics/                            # Cleaning audit logs, model_comparison.csv & SHAP rankings
├── app.py                                  # Stage 4: Interactive Streamlit "Biomass WTE Calculator"
├── biomass_hhv_lhv_analysis.ipynb          # Pre-executed Jupyter / Google Colab walkthrough notebook
├── requirements.txt                        # Python package dependencies
└── README.md
```

---

## 3. Methodology

### 3.1. Domain-Driven Mass-Balance Validation (`src/extract_and_clean.py`)
Starting from **315 raw dry-basis biomass samples** compiled from 30 peer-reviewed sources:
1. **Cross-Reference Deduplication (`-16 rows`)**: Removed duplicate entries sharing identical numerical proximate/ultimate compositions and $\text{HHV}$ across secondary literature compilations, leaving **299 unique samples**.
2. **Stoichiometric Basis Conversion (`daf` $\rightarrow$ `db`) on 24 Manure Samples**: Identified 24 livestock manure entries (Ref. `[26]`) where `Ash` was reported on a dry basis (`9.28–30.95 wt% db`) while `VM` and `FC` remained on a *dry ash-free* basis (`VM + FC = 99.99–100.04%`, causing `Ash + VM + FC > 105%`). Exact stoichiometric conversion was applied:
   $$\text{VM}_{\text{db}} = \text{VM}_{\text{daf}} \times \frac{100 - \text{Ash}_{\text{db}}}{\text{VM}_{\text{daf}} + \text{FC}_{\text{daf}}}, \qquad \text{FC}_{\text{db}} = \text{FC}_{\text{daf}} \times \frac{100 - \text{Ash}_{\text{db}}}{\text{VM}_{\text{daf}} + \text{FC}_{\text{daf}}}$$
3. **Ultimate Mass-Balance Filtering (`-22 rows`)**: Filtered samples whose total `C + H + O + N + S + Ash` fell outside `[90%, 105%]` (18 rows `< 90%` due to unreported as-received moisture or unmeasured inorganic carbonates; 4 rows `> 105%`), rather than forcing proportional rescaling that would distort C/H-to-HHV combustion stoichiometry. This yielded **277 verified dry-basis samples** (`87.94%` retention).

### 3.2. Multi-Scenario Machine Learning vs. Empirical Baseline (`src/train.py`)
- **Validation Protocol**: `80%` Train (`221` rows) / `20%` Test (`56` rows) split (`random_state=42`) with **5-Fold Cross-Validation** (`KFold`) inside leakage-free `Pipeline(SimpleImputer -> StandardScaler -> Estimator)` workflows.
- **Feature Scenarios**:
  - **Scenario A (Proximate Only)**: `FC, VM, Ash`
  - **Scenario B (Ultimate Only)**: `C, H, O, N, S`
  - **Scenario C (Combined)**: `FC, VM, Ash, C, H, O, N, S`
- **Empirical Chemical Engineering Baseline — Channiwala & Parikh (2002)** (*Fuel*, 81, 1051–1063):
  $$\text{HHV}_{\text{db}}\ (\text{MJ/kg}) = 0.3491C + 1.1783H + 0.1005S - 0.1034O - 0.0151N - 0.0211\text{Ash}$$

### 3.3. Thermodynamic LHV Derivation (`src/thermo.py`)
Predicted dry-basis $\text{HHV}_{\text{db}}$ is converted to *as-received* Lower Heating Value ($\text{LHV}_{\text{ar}}$) as a function of wet-basis moisture content $M\ (\text{wt\% ar})$ and dry-basis hydrogen $H_{\text{db}}\ (\text{wt\% db})$:
$$\text{LHV}_{\text{ar}} = \text{HHV}_{\text{db}}\left(1 - \frac{M}{100}\right) - 2.442 \times \left(8.936 \cdot \frac{H_{\text{db}}}{100}\left(1 - \frac{M}{100}\right) + \frac{M}{100}\right)$$
where $2.442\ \text{MJ/kg}$ is the enthalpy of vaporization of water at $25\ ^\circ\text{C}$ and $8.936\ \text{kg H}_2\text{O}/\text{kg H}$ is the stoichiometric oxidation mass ratio ($M_{\text{H}_2\text{O}} / M_{\text{H}_2}$). Setting $M = 0\%$ yields dry-basis $\text{LHV}_{\text{db}}$.

---

## 4. Experimental Evaluation Results

Exact benchmark metrics exported from `outputs/metrics/model_comparison.csv` (sorted by **Test RMSE** ascending; all RMSE and MAE values in **MJ/kg**):

| Rank (Test) | Scenario | Model | 5-Fold CV $R^2$ | CV RMSE | CV MAE | Test $R^2$ | Test RMSE | Test MAE |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Scenario B (Ultimate) | **Linear Regression** | 0.5249 | 1.3745 | 1.0753 | **0.7563** | **1.5039** | 1.0860 |
| 2 | Scenario B (Ultimate) | **Ridge Regression** | 0.5254 | 1.3741 | 1.0760 | **0.7554** | **1.5066** | 1.0895 |
| 3 | Scenario C (Combined) | **Linear Regression** | 0.4305 | 1.4645 | 1.0691 | **0.7495** | **1.5247** | **1.0728** |
| 4 | Scenario C (Combined) | **Ridge Regression** 🏆 *(Best CV)* | **0.5420** | **1.3504** | 1.0240 | **0.7462** | **1.5349** | 1.0989 |
| 5 | Scenario A (Proximate) | **Linear Regression** | 0.4638 | 1.4924 | 1.1425 | 0.6997 | 1.6696 | 1.2141 |
| 6 | Scenario A (Proximate) | **Ridge Regression** | 0.4638 | 1.4923 | 1.1428 | 0.6994 | 1.6702 | 1.2147 |
| 7 | Scenario C (Combined) | **LightGBM** | 0.4986 | 1.4189 | 1.0582 | 0.6743 | 1.7387 | 1.1495 |
| 8 | Scenario C (Combined) | **XGBoost** *(Best Tree CV)* | 0.5401 | 1.3715 | **1.0230** | 0.6733 | 1.7414 | 1.1570 |
| 9 | **Empirical Baseline** | **Channiwala-Parikh (2002)** | 0.1921 | 1.7538 | 1.2540 | **0.6698** | **1.7506** | 1.1259 |
| 10 | Scenario B (Ultimate) | Random Forest | 0.4828 | 1.4505 | 1.1139 | 0.6540 | 1.7919 | 1.2104 |
| 11 | Scenario C (Combined) | Random Forest | 0.5131 | 1.4059 | 1.0613 | 0.6537 | 1.7929 | 1.1530 |
| 12 | Scenario B (Ultimate) | XGBoost | 0.5078 | 1.4258 | 1.0912 | 0.6417 | 1.8237 | 1.2337 |
| 13 | Scenario A (Proximate) | XGBoost | 0.4181 | 1.5549 | 1.2165 | 0.6069 | 1.9101 | 1.3614 |
| 14 | Scenario B (Ultimate) | LightGBM | 0.4880 | 1.4505 | 1.0865 | 0.5969 | 1.9343 | 1.2528 |
| 15 | Scenario A (Proximate) | Random Forest | 0.3793 | 1.5943 | 1.2479 | 0.5932 | 1.9430 | 1.3593 |
| 16 | Scenario A (Proximate) | SVR (RBF) | 0.3469 | 1.6540 | 1.2505 | 0.5468 | 2.0509 | 1.3497 |
| 17 | Scenario A (Proximate) | LightGBM | 0.3651 | 1.6257 | 1.2460 | 0.4914 | 2.1727 | 1.4133 |
| 18 | Scenario C (Combined) | SVR (RBF) | 0.4356 | 1.5410 | 1.0959 | 0.3434 | 2.4687 | 1.3621 |
| 19 | Scenario B (Ultimate) | SVR (RBF) | 0.4170 | 1.5701 | 1.1463 | 0.3226 | 2.5075 | 1.3549 |

### Key Takeaways & Visual Diagnostics

![Parity Plot: Best ML Model vs Channiwala-Parikh (2002)](outputs/figures/parity_actual_vs_predicted.png)

1. **Thermodynamic Additivity & Collinearity Control**: Because standard combustion enthalpy is fundamentally linear in elemental mass fractions, $L_2$-regularized **Ridge Regression (Scenario C)** achieves the lowest 5-Fold CV error (`CV RMSE = 1.3504 MJ/kg`) while resolving sum-to-100% multicollinearity between proximate and ultimate components. On the held-out test set, it reduces RMSE by **12.3%** compared to the **Channiwala-Parikh (2002)** correlation (`1.535` vs. `1.751 MJ/kg`) and improves $R^2$ from `0.6698` to `0.7462` with zero systematic residual bias (`Mean Bias = +0.015 MJ/kg`, two-sided $t$-test $p = 0.944$).
2. **Explainable AI (SHAP) Verification**:

![SHAP Summary Plot (Beeswarm)](outputs/figures/shap_summary_beeswarm.png)

   - **Exothermic Fuel Drivers (`+`)**: Elemental Carbon **`C (wt%)`** dominates predictive attribution (`Mean |SHAP| = 0.604 MJ/kg`), followed by combustible **Fixed Carbon (`FC`, `0.378 MJ/kg`)** and **Volatile Matter (`VM`, `0.372 MJ/kg`)**.
   - **Inert Diluent & Partial Oxidation Penalties (`−`)**: **`Ash (wt%)`** (`0.350 MJ/kg`) acts as a non-combustible mineral diluent, while bound **`O (wt%)`** (`0.238 MJ/kg`) reduces calorific output because C–O and O–H functional groups represent pre-oxidized fuel states along the Van Krevelen trajectory.
   - **Stoichiometric Variance of Hydrogen (`H`, `+`)**: While **`H (wt%)`** exhibits the steepest positive specific enthalpy slope per unit mass (`+0.188 MJ/kg` per `wt% H`), its narrow natural stoichiometric band across raw lignocellulosic biomass (`~4.5–6.7 wt%`) yields a moderate total variance contribution (`Mean |SHAP| = 0.097 MJ/kg`).

---

## 5. Installation & Local Usage

### 5.1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/Imamhanif20/biomass-hhv-lhv-predictor.git
cd biomass-hhv-lhv-predictor

# Create virtual environment
python -m venv venv

# Activate on Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# Activate on macOS / Linux:
# source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 5.2. Reproduce Full Data, Training & SHAP Pipeline

All scripts use portable `pathlib.Path` relative resolution and can be executed directly from the repository root:

```bash
# Stage 1: Extract Word dataset, validate mass balances & generate EDA plots
python src/extract_and_clean.py

# Stage 2: Train 3-scenario models with 5-Fold CV & export .joblib pipelines
python src/train.py

# Stage 3: Generate 300 DPI Parity, Residual, Model Comparison & SHAP plots
python src/evaluate_shap.py
```

### 5.3. Launch the Interactive Streamlit Web Calculator

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser to access:
- **Calculator Tab**: Real-time dry-basis $\text{HHV}_{\text{db}}$ and wet-basis $\text{LHV}_{\text{ar}}$ predictions, Channiwala-Parikh benchmark comparison (`%` delta), automatic mass-balance deviation warnings with one-click **`Normalisasi ke 100%`**, dynamic moisture sensitivity curves, and local per-sample SHAP explanations.
- **Model Performance & SHAP Tab**: Interactive `model_comparison.csv` explorer and 300 DPI diagnostic figures.
