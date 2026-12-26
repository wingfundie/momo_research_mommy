"""Shared realized windows and annualized deflated Sharpe for daily research."""
from statistics import NormalDist

import numpy as np

REGIMES = {
    "full_2022_2026": ("2022-01-01", "2026-12-20"),
    "pre_val_2022_2023": ("2022-01-01", "2023-12-31"),
    "val_2024_2025": ("2024-01-01", "2025-12-31"),
    "holdout_2026_sep": ("2026-01-01", "2026-09-20"),
    "prosp_oos_sep_dec": ("2026-09-21", "2026-12-20"),
}


def deflated_sharpe(returns, trials):
    """Expected maximum under a zero-SR null and skew/kurtosis adjusted annual SE."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if len(r) < 3 or not r.std():
        return dict(dsr=np.nan, sharpe_se=np.nan, trials=trials)
    z = (r - r.mean()) / r.std()
    sr = np.sqrt(365) * r.mean() / r.std(ddof=1)
    variance = 365 - np.sqrt(365) * sr * (z**3).mean() + ((z**4).mean() - 1) * sr**2 / 4
    se = np.sqrt(variance / (len(r) - 1))
    normal = NormalDist()
    g = np.euler_gamma
    expected = 0 if trials == 1 else np.sqrt(365 / (len(r) - 1)) * (
        (1 - g) * normal.inv_cdf(1 - 1 / trials) + g * normal.inv_cdf(1 - 1 / (np.e * trials)))
    return dict(dsr=normal.cdf((sr - expected) / se), sharpe_se=se, trials=trials)
