"""Causal daily time-series trend and Carver breakout walk-forward comparison."""
from pathlib import Path
import sys
from itertools import product

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.phase5 import (PIT, STATIC, BUFFER, CONTROLS, TS_DIR, Market, Study, average, per_control,
                            signals, shrunk, metrics, windows)

BASE = {"ts": "ts_equal_vol60", "bo": "bo_carver5_q_vol60"}
MID = {"ts": "ts_mid_4_8_buffered", "bo": "bo_mid_10_20_40_buffered"}
STYLES = dict(zip(CONTROLS, ("daily", "ema5", "buffered")))


def run(study, m):
    study.start(m)
    btc = m.c.BTCUSDT
    gate = pd.Series(False, index=btc.index)
    for a, b in [(8, 32), (16, 64)]:
        gate |= (btc.ewm(span=a, adjust=False).mean() < btc.ewm(span=b, adjust=False).mean()).shift(fill_value=False)
    apr = m.pack((-(m.same_full + m.mid_full).rolling(7, min_periods=7).mean() * 365).shift())

    for window in (60, 90):
        sigma = m.returns.rolling(window, min_periods=window).std() * np.sqrt(365)
        vol = m.pack(sigma.shift())
        for family in ("ts", "bo"):
            x = signals(m, window, family, "ts")
            eq = per_control(x, average)
            shrink = per_control(x, lambda v: shrunk(m, v, sigma.to_numpy()))

            def simulate(name, forecast, control, short=1., carry=False, candidate=True, report=True):
                f = m.pack(pd.DataFrame(forecast).shift())
                valid = m.live & np.isfinite(f) & (vol > 0)
                risk = np.divide(.1, vol, out=np.zeros_like(vol), where=valid)
                # 10% risk budget per name at full conviction. Leave unused risk in cash.
                multiplier = gate.to_numpy()[:, None] if short == "gated" else short
                conviction = np.where(f < 0, f * multiplier, f) / 20
                if carry:
                    conviction *= np.where(np.sign(conviction) * apr > .35, .5, 1.)
                if short == "gated" or short == 0:
                    valid &= (f >= 0) | (multiplier != 0)
                w = m.control(risk * conviction, valid, control, normal=risk * .5,
                              allow_short=gate.to_numpy() if short == 'gated' else None)
                return study.add(name, w, candidate=candidate, report=report, family=family,
                                 vol_window=window, turnover_control=control,
                                 short_scale=str(short), carry_filter=carry)

            for scheme, forecast in (("equal", eq), ("shrink80_fixed", shrink)):
                for control, (condition, short, carry) in product(
                        CONTROLS, [("sym", 1., False), ("short50", .5, False), ("carry", 1., True)]):
                    name = f"{family}_{scheme}_vol{window}_{STYLES[control]}_{condition}"
                    if window == 60 and scheme == "equal" and condition == "sym":
                        name = BASE[family] + "_" + STYLES[control]
                    simulate(name, forecast[control], control, short, carry)
            if window == 60:
                x = x[BUFFER]
                mid = average(x[:, :, 1:3] if family == "ts" else x[:, :, :3])
                simulate(MID[family], mid, BUFFER)
                for speed, sub in (("fast", x[:, :, :2]), ("slow", x[:, :, -2:])):
                    simulate(f"{family}_{speed}_buffered", average(sub), BUFFER)
                for short, carry in product((1., .5, .25, 0., "gated"), (False, True)):
                    tag = "btc_trend_gated_shorts" if short == "gated" else f"short{int(100*short)}"
                    name = BASE[family] + "_buffered_" + tag + ("_carry" if carry else "")
                    if not carry and short == 1.:
                        name = BASE[family] + "_buffered"
                    elif carry and short == 1.:
                        name = f"{family}_equal_vol60_buffered_carry"
                    elif not carry and short == .5:
                        name = f"{family}_equal_vol60_buffered_short50"
                    if name in study.states:
                        d = study.states[name]
                    else:
                        selected = not carry and short in (0., "gated")
                        d = simulate(name, eq[BUFFER], BUFFER, short, carry, selected, True)
                    for regime, period in windows(d):
                        study.ablation.append(dict(universe=m.universe, strategy=name, family=family,
                                                   short_scale=str(short), btc_trend_gated_shorts=short=="gated",
                                                   carry_filter=carry, regime=regime, **metrics(period, study.trials)))
            del x
    study.stitch("ts_equal_vol60_buffered")


if __name__ == "__main__":
    study = Study(TS_DIR, 82, False)
    study.meta.update(conviction="forecast / 20 times 10% risk cap, no leverage of unused risk",
                      carry="7-day realized notional funding APR through prior close, half above 35% adverse",
                      candidates="72 factorial plus mid, fast, slow, long-only and BTC-gated buffered per family")
    for universe in (PIT, STATIC):
        run(study, Market(universe))
    study.finish()
