
"""
principal_spectra_nonlinear.py

Thickness-aware synthesis of principal-axis spectra (Ta, Tb, Tc) from
randomly oriented absorbance spectra. This implementation avoids
pre-normalizing mixed/oriented absorbance to a common thickness, and
instead fits *principal absorption coefficients* per unit thickness
(α_a, α_b, α_c) using a nonlinear model in transmittance.

The approach follows the observation that only principal absorbances
obey Beer–Lambert strictly. For a measurement i with thickness d_i and
orientation (θ_i, φ_i), the measured transmittance is modeled as

    T_i = w_{i,a} 10^{-α_a d_i} + w_{i,b} 10^{-α_b d_i} + w_{i,c} 10^{-α_c d_i},

where the geometric weights are
    w_{i,a} = cos^2(θ_i) sin^2(φ_i),
    w_{i,b} = sin^2(θ_i) sin^2(φ_i),
    w_{i,c} = cos^2(φ_i).

We estimate (α_a, α_b, α_c) at each wavenumber by minimizing the residuals
between measured and modeled transmittances with nonnegativity bounds.
Principal spectra at a reference thickness (default 1 cm = 10 mm) are then
reported as:

    A_a(ref_mm) = α_a * ref_mm,   T_a(ref_mm) = 10^{-A_a(ref_mm)},

and likewise for b and c.

This file mirrors the function naming and NumPy-style docstrings of the
original script for easier drop-in replacement.

Dependencies
------------
- numpy
- pandas
- scipy (optimize.least_squares)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# -----------------------------------------------------------------------------
# Geometry
# -----------------------------------------------------------------------------

def build_coefficient_matrix(
    theta_rad: np.ndarray,
    phi_rad: np.ndarray
) -> np.ndarray:
    """
    Build orientation weights for principal axes.

    The returned array has shape (n_measurements, 3) with columns corresponding to
    the geometric weights multiplying the principal-axis transmittances along a, b, c:

        col_a = cos^2(theta) * sin^2(phi)
        col_b = sin^2(theta) * sin^2(phi)
        col_c = cos^2(phi)

    Parameters
    ----------
    theta_rad : ndarray of shape (n_measurements,)
        Polarization angle θ in radians.
    phi_rad : ndarray of shape (n_measurements,)
        Polarization angle φ in radians.

    Returns
    -------
    ndarray of shape (n_measurements, 3)
        Design/weight matrix for the linear combination of transmittances.

    Notes
    -----
    This matches the convention used in the original C code.
    """
    if theta_rad.shape != phi_rad.shape:
        raise ValueError("theta_rad and phi_rad must have the same shape.")

    w_a = np.cos(theta_rad)**2 * np.sin(phi_rad)**2
    w_b = np.sin(theta_rad)**2 * np.sin(phi_rad)**2
    w_c = np.cos(phi_rad)**2

    return np.column_stack([w_a, w_b, w_c])


# -----------------------------------------------------------------------------
# Forward model and helpers
# -----------------------------------------------------------------------------

def _model_transmittance_from_alpha(
    alpha: np.ndarray,
    weights: np.ndarray,
    thickness_mm: np.ndarray
) -> np.ndarray:
    """
    Compute modeled transmittance given principal absorption coefficients.

    Parameters
    ----------
    alpha : ndarray of shape (3,)
        Principal absorption per millimeter (α_a, α_b, α_c).
    weights : ndarray of shape (n_measurements, 3)
        Geometric weights (columns correspond to a, b, c).
    thickness_mm : ndarray of shape (n_measurements,)
        Sample thickness for each measurement in millimeters.

    Returns
    -------
    ndarray of shape (n_measurements,)
        Modeled transmittance for each measurement.
    """
    # Per-axis transmittance at each measurement thickness
    # (broadcast: (n_meas,3) * (3,) and exp per axis)
    # T_axis = 10^{-alpha_k * d_i}
    T_axes = np.power(10.0, -alpha * thickness_mm[:, None])
    # Weighted sum of axis transmittances -> mixed measurement
    return np.sum(weights * T_axes, axis=1)


def _initial_linear_guess(
    A_weights: np.ndarray,
    thickness_mm: np.ndarray,
    A_measured_row: np.ndarray
) -> np.ndarray:
    """
    Compute a linearized initial guess for alpha per wavenumber.

    Uses the small-absorbance approximation:
        A_i ≈ d_i * (w_{i,a} α_a + w_{i,b} α_b + w_{i,c} α_c)

    Parameters
    ----------
    A_weights : ndarray of shape (n_measurements, 3)
        Geometric weight matrix.
    thickness_mm : ndarray of shape (n_measurements,)
        Thicknesses in mm.
    A_measured_row : ndarray of shape (n_measurements,)
        Measured absorbance for one wavenumber (unitless).

    Returns
    -------
    ndarray of shape (3,)
        Nonnegative least-squares (clipped) initial guess for α.
    """
    W = A_weights * thickness_mm[:, None]  # (n_meas, 3)
    # Solve W @ alpha ≈ A  (unconstrained), then clip to nonnegative
    alpha0, *_ = np.linalg.lstsq(W, A_measured_row, rcond=None)
    return np.clip(alpha0, 0.0, np.inf)


# -----------------------------------------------------------------------------
# Estimation (per wavenumber) and vectorized driver
# -----------------------------------------------------------------------------

def estimate_principal_axis_transmittance(
    T_obs: np.ndarray,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    thickness_mm: np.ndarray,
    robust: bool = True,
    max_nfev: int = 200,
    ftol: float = 1e-10,
    xtol: float = 1e-10
) -> np.ndarray:
    """
    Estimate principal-axis transmittances (Ta, Tb, Tc) at *reference thickness 1 mm*
    from multiple randomly oriented measurements at arbitrary thicknesses.

    The routine actually fits principal absorption per mm (α_a, α_b, α_c) for
    each wavenumber via a nonlinear least-squares solver, then converts to
    transmittance at 1 mm. Most users will call
    `apply_principal_spectra_to_dataframe`, which returns results at 1 cm.

    Parameters
    ----------
    T_obs : ndarray of shape (n_wavenumbers, n_measurements)
        Observed transmittance per wavenumber and measurement.
    theta_deg : ndarray of shape (n_measurements,)
        θ angles in degrees.
    phi_deg : ndarray of shape (n_measurements,)
        φ angles in degrees.
    thickness_mm : ndarray of shape (n_measurements,)
        Sample thickness in millimeters for each measurement.
    robust : bool, optional
        If True, use a robust 'soft_l1' loss; otherwise 'linear' (L2).
    max_nfev : int, optional
        Maximum function evaluations per wavenumber.
    ftol, xtol : float, optional
        Solver tolerances.

    Returns
    -------
    ndarray of shape (n_wavenumbers, 3)
        Principal-axis transmittances at **1 mm** thickness: (Ta1mm, Tb1mm, Tc1mm).

    Notes
    -----
    Results at other thicknesses can be obtained by exponentiation:
        T_a(d_mm) = 10^{-α_a * d_mm}
    """
    n_wavenumbers, n_meas = T_obs.shape
    theta_rad = np.deg2rad(theta_deg)
    phi_rad = np.deg2rad(phi_deg)
    weights = build_coefficient_matrix(theta_rad, phi_rad)

    # Convert observed absorbance for linearized initialization
    A_obs = -np.log10(np.clip(T_obs, 1e-100, 1.0))

    # Storage for per-row α and 1-mm transmittance
    alpha_all = np.zeros((n_wavenumbers, 3), dtype=float)

    loss = 'soft_l1' if robust else 'linear'

    for k in range(n_wavenumbers):
        A_row = A_obs[k]                  # (n_meas,)
        alpha0 = _initial_linear_guess(weights, thickness_mm, A_row)

        def residuals(alpha):
            T_model = _model_transmittance_from_alpha(alpha, weights, thickness_mm)
            return T_obs[k] - T_model

        res = least_squares(residuals, alpha0, bounds=(0.0, np.inf),
                            loss=loss, max_nfev=max_nfev, ftol=ftol, xtol=xtol)
        alpha_all[k] = np.clip(res.x, 0.0, np.inf)

    # Return 1-mm transmittances (convenient base thickness for composition)
    T1mm = np.power(10.0, -alpha_all)   # (n_wavenumbers, 3)
    return T1mm


def apply_principal_spectra_to_dataframe(
    Abs_spectra: pd.DataFrame,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    thickness_mm: np.ndarray,
    evaluate_model: bool = False,
    reference_mm: float = 10.0,
    robust: bool = True
) -> pd.DataFrame:
    """
    Synthesize principal-axis spectra from randomly oriented absorbance data
    measured at arbitrary thicknesses.

    This function fits principal absorption per mm via a per-wavenumber nonlinear
    model in transmittance, avoiding invalid pre-scaling of mixed absorbance.
    It returns principal transmittance and absorbance at `reference_mm` (default 10 mm = 1 cm).

    Parameters
    ----------
    Abs_spectra : DataFrame
        Input spectra with columns: 'wavenumber', and one column per measurement
        containing absorbance at *that measurement's thickness*.
    theta_deg : ndarray of shape (n_measurements,)
        θ angles (degrees) for each measurement.
    phi_deg : ndarray of shape (n_measurements,)
        φ angles (degrees) for each measurement.
    thickness_mm : ndarray of shape (n_measurements,)
        Thickness (mm) for each measurement.
    evaluate_model : bool, optional
        If True, adds simple residual statistics per wavenumber.
    reference_mm : float, optional
        Thickness (mm) at which to report principal spectra (default 10.0 = 1 cm).
    robust : bool, optional
        Use robust loss in the nonlinear fit (soft_l1).

    Returns
    -------
    DataFrame
        Columns: wavenumber, Ta, Tb, Tc, Aa, Ab, Ac (at `reference_mm`).
        If `evaluate_model=True`, additional columns: 'rms_residual'.
    """
    # Parse inputs
    wn = Abs_spectra["wavenumber"].to_numpy(dtype=float)
    A_meas = Abs_spectra.drop(columns="wavenumber").to_numpy(dtype=float)
    theta_deg = np.asarray(theta_deg, dtype=float)
    phi_deg = np.asarray(phi_deg, dtype=float)
    thickness_mm = np.asarray(thickness_mm, dtype=float)

    if not (A_meas.shape[1] == theta_deg.size == phi_deg.size == thickness_mm.size):
        raise ValueError("Mismatch among number of spectra, angles, or thicknesses.")

    # Convert measured absorbance to transmittance (no thickness scaling)
    T_obs = np.power(10.0, -np.clip(A_meas, a_min=0.0, a_max=None))

    # Estimate principal transmittances at 1 mm via nonlinear fit
    T1mm = estimate_principal_axis_transmittance(
        T_obs=T_obs,
        theta_deg=theta_deg,
        phi_deg=phi_deg,
        thickness_mm=thickness_mm,
        robust=robust
    )  # shape (n_wavenumbers, 3)

    # Scale principal spectra to requested reference thickness
    # T(d) = (T@1mm) ** d_mm  because 10^{-α d} = (10^{-α})^{d}
    TaTbTc = np.power(T1mm, reference_mm)             # (n_wavenumbers, 3)
    AaAbAc = -np.log10(np.clip(TaTbTc, 1e-100, 1.0))   # absorbance at reference_mm

    out = pd.DataFrame(
        np.column_stack([wn, TaTbTc, AaAbAc]),
        columns=["wavenumber", "Ta", "Tb", "Tc", "Aa", "Ab", "Ac"]
    )

    if evaluate_model:
        # Compute residuals at the measured thicknesses using fitted α
        # α = -log10(T1mm) (per mm), so T_model_i = sum_j w_ij * 10^{-α_j d_i}
        alpha = -np.log10(np.clip(T1mm, 1e-100, 1.0))  # (n_wavenumbers, 3)
        theta_rad = np.deg2rad(theta_deg)
        phi_rad = np.deg2rad(phi_deg)
        weights = build_coefficient_matrix(theta_rad, phi_rad)

        rms = np.empty(wn.size, dtype=float)
        for k in range(wn.size):
            T_model = np.sum(weights * np.power(10.0, -alpha[k] * thickness_mm[:, None]), axis=1)
            resid = T_obs[k] - T_model
            rms[k] = np.sqrt(np.mean(resid**2))
        out["rms_residual"] = rms

    return out


# -----------------------------------------------------------------------------
# Backward-compatibility helpers (optional)
# -----------------------------------------------------------------------------

def calc_transmittance(
    principal_Ts: np.ndarray,
    theta_rad: np.ndarray,
    phi_rad: np.ndarray,
    d: float
) -> np.ndarray:
    """
    Compute mixed transmittance at thickness `d` (mm) from principal transmittances
    given *at 1 mm*. This mirrors the original helper name/signature.

    Parameters
    ----------
    principal_Ts : ndarray of shape (3,)
        Principal-axis transmittances at 1 mm (Ta1mm, Tb1mm, Tc1mm).
    theta_rad : ndarray of shape (n_measurements,)
        θ angles in radians.
    phi_rad : ndarray of shape (n_measurements,)
        φ angles in radians.
    d : float
        Thickness in millimeters.

    Returns
    -------
    ndarray of shape (n_measurements,)
        Predicted mixed transmittance at thickness d.
    """
    weights = build_coefficient_matrix(theta_rad, phi_rad)
    T_axes = principal_Ts ** d
    return weights @ T_axes
