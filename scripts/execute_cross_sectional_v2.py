"""Pre-registered 6 x 2 x 3 XS grid on historical membership and the repaired snapshot."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.execute_cross_sectional_trend_study import ic_weighted_forecast
from scripts.phase5 import PIT, STATIC, CONTROLS, XS_DIR, Market, Study, average, per_control, signals, dot


def families(m):
    """Each family's forecast for every turnover control."""
    x = signals(m, 60, "ts", "xs")
    yield "xsm_equal_all5", per_control(x, average)
    yield "xsm_no28_equal4", per_control(x, lambda v: average(v[:, :, 1:]))
    yield "xsm_slow3", per_control(x, lambda v: average(v[:, :, 2:]))
    yield "xsm_ic20_all5", per_control(x, lambda v: ic_weighted_forecast(
        v, m.c, m.o, (20,), history_days=730, membership=m.members, close_prices=m.c).to_numpy())
    x = signals(m, 60, "bo", "xs")
    yield "xsb_carver5", per_control(x, average)
    yield "xsb_mid3", per_control(x, lambda v: average(v[:, :, :3]))


def run(study, m):
    study.start(m)
    returns = m.returns
    btc = returns.BTCUSDT
    beta = m.pack((returns.rolling(90, min_periods=90).cov(btc) / btc.rolling(90).var().to_numpy()[:, None]).shift())
    vol = m.pack((returns.rolling(60, min_periods=60).std() * np.sqrt(365)).clip(lower=.40).shift())
    checks = {}
    for family, forecast in families(m):
        for mode in ("dollar_neutral", "beta_neutral"):
            dn = mode == "dollar_neutral"
            for control in CONTROLS:
                signal = m.pack(pd.DataFrame(forecast[control]).shift())
                valid = m.live & np.isfinite(signal) & (vol > 0)
                if not dn:
                    valid &= np.isfinite(beta)
                ranks = pd.DataFrame(np.where(valid, signal, np.nan)).rank(axis=1, pct=True)
                centered = ranks.sub(ranks.mean(axis=1), axis=0).to_numpy()
                raw = np.divide(centered, vol, out=np.zeros_like(vol), where=valid)
                exposure = np.where(valid, 1. if dn else beta, 0.)
                name = "__".join((family, mode, control))
                w = m.control(raw, valid, control, exposure)
                residual = dot(w, exposure)
                checks[name] = float(abs(residual).max())
                assert checks[name] < (1e-10 if dn else 1e-8)
                study.add(name, w, family=family, neutrality=mode, turnover_control=control,
                          extra=dict(neutrality_residual=residual))
    m.meta["neutrality_checks"] = checks
    study.stitch("xsm_no28_equal4__dollar_neutral__carver_buffer_25pct")


if __name__ == "__main__":
    study = Study(XS_DIR, 36, True)
    study.meta.update(vol_floor=.4, vol_window=60, beta_window=90)
    for universe in (PIT, STATIC):
        run(study, Market(universe))
    study.finish()
