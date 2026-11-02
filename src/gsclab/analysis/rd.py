"""Rate-distortion comparisons: Bjøntegaard delta rate / PSNR.

Rates may be in any unit (they enter as log10). Only the overlapping PSNR (for BD-rate)
or log-rate (for BD-PSNR) interval is integrated; `None` is returned when the curves
overlap too little to say anything (PROTOCOL §2).
"""
import numpy as np
from scipy.interpolate import PchipInterpolator


def _sorted(x, y):
    order = np.argsort(x)
    return np.asarray(x, dtype=float)[order], np.asarray(y, dtype=float)[order]


def _integral(x, y, low, high, method):
    x, y = _sorted(x, y)
    if method == "pchip":
        curve = PchipInterpolator(x, y)
        return float(curve.integrate(low, high))
    coefficients = np.polyfit(x, y, 3)
    antiderivative = np.polyint(coefficients)
    return float(np.polyval(antiderivative, high) - np.polyval(antiderivative, low))


def bd_rate(rate_ref, psnr_ref, rate_test, psnr_test, method="pchip", min_overlap_db=0.05):
    """Average rate change (%) of `test` vs `ref` at equal PSNR (negative = test smaller)."""
    log_ref, log_test = np.log10(rate_ref), np.log10(rate_test)
    low = max(min(psnr_ref), min(psnr_test))
    high = min(max(psnr_ref), max(psnr_test))
    if high - low < min_overlap_db:
        return None
    ref = _integral(psnr_ref, log_ref, low, high, method)
    test = _integral(psnr_test, log_test, low, high, method)
    return float((10 ** ((test - ref) / (high - low)) - 1) * 100)


def bd_psnr(rate_ref, psnr_ref, rate_test, psnr_test, method="pchip", min_overlap=0.01):
    """Average PSNR change (dB) of `test` vs `ref` at equal rate (positive = test better)."""
    log_ref, log_test = np.log10(rate_ref), np.log10(rate_test)
    low = max(min(log_ref), min(log_test))
    high = min(max(log_ref), max(log_test))
    if high - low < min_overlap:
        return None
    ref = _integral(log_ref, psnr_ref, low, high, method)
    test = _integral(log_test, psnr_test, low, high, method)
    return float((test - ref) / (high - low))
