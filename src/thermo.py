"""Chemical Engineering Thermodynamic Utilities for Biomass Heating Value.

Provides:
1. Lower Heating Value on dry basis (LHV_db) from HHV_db and H_db.
2. Lower Heating Value on as-received basis (LHV_ar) accounting for moisture (M)
   and combustion-formed water from hydrogen (H_db).
3. Higher Heating Value on as-received basis (HHV_ar).
4. Empirical baseline correlation of Channiwala & Parikh (2002) for dry-basis HHV.

Reference Constants (25 °C standard state):
- Latent heat of vaporization of water, h_fg = 2.442 MJ/kg H2O
- Stoichiometric mass ratio H2O / H2 = 18.01528 / 2.01588 ≈ 8.936 kg H2O / kg H
"""

from __future__ import annotations

from typing import Union
import numpy as np
import pandas as pd

ArrayLikeOrFloat = Union[float, int, np.ndarray, pd.Series]

LATENT_HEAT_WATER_MJ_PER_KG: float = 2.442
H_TO_H2O_MASS_RATIO: float = 8.936


def _validate_percentage(value: ArrayLikeOrFloat, name: str, allow_100: bool = True) -> None:
    """Validate percentage inputs lie within physical bounds [0, 100] (or [0, 100))."""
    arr = np.asarray(value, dtype=float)
    if np.isnan(arr).any():
        raise ValueError(f"Input '{name}' mengandung nilai NaN.")
    if (arr < 0.0).any():
        raise ValueError(f"Input '{name}' tidak boleh bernilai negatif.")
    if allow_100 and (arr > 100.0).any():
        raise ValueError(f"Input '{name}' tidak boleh melebihi 100 wt%.")
    if not allow_100 and (arr >= 100.0).any():
        raise ValueError(f"Input '{name}' harus kurang dari 100 wt% (0 <= {name} < 100).")


def hhv_db_to_ar(hhv_db: ArrayLikeOrFloat, moisture_ar: ArrayLikeOrFloat = 0.0) -> ArrayLikeOrFloat:
    """Convert dry-basis HHV (MJ/kg db) to as-received HHV (MJ/kg ar).

    Formula:
        HHV_ar = HHV_db * (1 - M / 100)
    """
    _validate_percentage(moisture_ar, "moisture_ar (M)", allow_100=False)
    return hhv_db * (1.0 - moisture_ar / 100.0)


def calculate_lhv_ar(
    hhv_db: ArrayLikeOrFloat,
    h_db: ArrayLikeOrFloat,
    moisture_ar: ArrayLikeOrFloat = 0.0,
) -> ArrayLikeOrFloat:
    """Calculate as-received Lower Heating Value (LHV_ar, MJ/kg) from HHV_db, H_db, and M.

    Thermodynamic mass & enthalpy balance formula:
        LHV_ar = HHV_db * (1 - M/100) - 2.442 * (8.936 * (H_db/100) * (1 - M/100) + M/100)

    Args:
        hhv_db: Higher Heating Value on dry basis (MJ/kg db).
        h_db: Hydrogen mass fraction on dry basis (wt% db, 0-100).
        moisture_ar: Moisture content on as-received/wet basis (wt% ar, 0 <= M < 100).

    Returns:
        LHV on as-received basis (MJ/kg ar). Scalar float if all inputs are scalar,
        otherwise numpy ndarray / pandas Series matching inputs.
    """
    _validate_percentage(h_db, "h_db (H_db)", allow_100=True)
    _validate_percentage(moisture_ar, "moisture_ar (M)", allow_100=False)

    dry_fraction = 1.0 - (moisture_ar / 100.0)
    water_from_hydrogen = H_TO_H2O_MASS_RATIO * (h_db / 100.0) * dry_fraction
    free_moisture = moisture_ar / 100.0

    lhv_ar = (hhv_db * dry_fraction) - LATENT_HEAT_WATER_MJ_PER_KG * (water_from_hydrogen + free_moisture)
    if np.isscalar(hhv_db) and np.isscalar(h_db) and np.isscalar(moisture_ar):
        return float(lhv_ar)
    return lhv_ar


def calculate_lhv_db(
    hhv_db: ArrayLikeOrFloat,
    h_db: ArrayLikeOrFloat,
) -> ArrayLikeOrFloat:
    """Calculate dry-basis Lower Heating Value (LHV_db, MJ/kg db) from HHV_db and H_db.

    Special case of calculate_lhv_ar with moisture M = 0%:
        LHV_db = HHV_db - 2.442 * (8.936 * (H_db / 100))
    """
    return calculate_lhv_ar(hhv_db=hhv_db, h_db=h_db, moisture_ar=0.0)


def derive_heating_values(
    hhv_db: ArrayLikeOrFloat,
    h_db: ArrayLikeOrFloat,
    moisture_ar: ArrayLikeOrFloat = 0.0,
) -> dict[str, ArrayLikeOrFloat]:
    """Convenience helper returning HHV_db, LHV_db, HHV_ar, and LHV_ar together (MJ/kg)."""
    return {
        "HHV_db": float(hhv_db) if np.isscalar(hhv_db) else hhv_db,
        "LHV_db": calculate_lhv_db(hhv_db=hhv_db, h_db=h_db),
        "HHV_ar": hhv_db_to_ar(hhv_db=hhv_db, moisture_ar=moisture_ar),
        "LHV_ar": calculate_lhv_ar(hhv_db=hhv_db, h_db=h_db, moisture_ar=moisture_ar),
    }


def channiwala_parikh_hhv(
    c_db: ArrayLikeOrFloat,
    h_db: ArrayLikeOrFloat,
    s_db: ArrayLikeOrFloat,
    o_db: ArrayLikeOrFloat,
    n_db: ArrayLikeOrFloat,
    ash_db: ArrayLikeOrFloat,
) -> ArrayLikeOrFloat:
    """Empirical correlation of Channiwala & Parikh (2002) for dry-basis HHV (MJ/kg).

    Reference:
        S.A. Channiwala, P.P. Parikh, "A unified correlation for estimating HHV of
        solid, liquid and gaseous fuels", Fuel 81 (2002) 1051-1063.

    Formula (inputs in wt% dry basis):
        HHV = 0.3491*C + 1.1783*H + 0.1005*S - 0.1034*O - 0.0151*N - 0.0211*Ash
    """
    hhv = (
        0.3491 * c_db
        + 1.1783 * h_db
        + 0.1005 * s_db
        - 0.1034 * o_db
        - 0.0151 * n_db
        - 0.0211 * ash_db
    )
    if all(np.isscalar(v) for v in (c_db, h_db, s_db, o_db, n_db, ash_db)):
        return float(hhv)
    return hhv
