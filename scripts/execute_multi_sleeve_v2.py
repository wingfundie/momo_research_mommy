"""Fixed economic sleeves. Net common perpetual legs before charging execution costs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.phase5 import (ROOT, EXTRA, PIT, BPS, XS_DIR, TS_DIR, PAIRS_DIR, MULTI_DIR, Market, dot,
                            full, metrics, windows, digest, write_manifest, save)

OUT = ROOT / MULTI_DIR
XS = ("xsm_no28_equal4__dollar_neutral__carver_buffer_25pct",
      "xsb_carver5__dollar_neutral__carver_buffer_25pct")
TS = ("ts_equal_vol60_buffered", "bo_carver5_q_vol60_buffered")
ASYM = tuple(name+"_short50_carry" for name in TS)
PAIRS = [f"{f}__dollar_neutral__buffer_25pct__no_carry" for f in ("divergent_blend", "ewmac_no28")]
BOOKS = {
    "xs_only": ["XS"], "ts_sym_only": ["TS_sym"], "ts_asym_carry_only": ["TS_asym_carry"],
    "pairs_only": ["Pairs"], "pairs_ewmac_no28_reference": ["Pairs_ref"],
    "two_sleeve_xs_ts_sym": ["XS", "TS_sym"], "two_sleeve_xs_ts_asym": ["XS", "TS_asym_carry"],
    "three_sleeve_xs_ts_sym_pairs": ["XS", "TS_sym", "Pairs"],
    "three_sleeve_xs_ts_asym_pairs": ["XS", "TS_asym_carry", "Pairs"],
}


def load(m, paths):
    def blend(path, keys):
        with np.load(path) as data:
            assert list(data["symbols"]) == m.names and np.array_equal(data["dates"], m.index.to_numpy())
            ids = data["ids"]
            dense = np.zeros((len(ids), len(m.names)+1))
            dense[m.rows, ids] = sum(data[key] for key in keys) / len(keys)
            return m.pack(dense[:, :-1])

    sleeves = {"XS": blend(paths[0], XS), "TS_sym": blend(paths[1], TS),
               "TS_asym_carry": blend(paths[1], ASYM)}
    legs = pd.read_parquet(paths[2], filters=[("spec", "in", PAIRS)])
    for key, spec in zip(("Pairs", "Pairs_ref"), PAIRS):
        w = legs[legs.spec == spec].pivot(index="timestamp", columns="symbol", values="weight")
        assert w.index.tz_localize(None).equals(m.index)
        sleeves[key] = m.pack(w.reindex(columns=m.names, fill_value=0))
        np.testing.assert_allclose(sleeves[key].sum(1), 0, atol=1e-12)
    # Confirm that the overlapping PIT legs reproduce the canonical book, including funding.
    canonical = pd.read_parquet(paths[3], filters=[("spec", "in", PAIRS)])
    for key, spec in zip(("Pairs", "Pairs_ref"), PAIRS):
        f = canonical[canonical.spec == spec]
        d = m.account(sleeves[key])
        for field in ["gross_return", "funding_return", "fees", "turnover", "net_return"]:
            np.testing.assert_allclose(d[field], f[field], atol=1e-12, rtol=0, err_msg=field)
    return sleeves


def combine(m, sleeves, keys):
    # Equal standalone risk budgets. Use a common final scalar so relative budgets survive the cap.
    units = [sleeves[k] / np.maximum(m.risk(sleeves[k]), 1e-12)[:, None] for k in keys]
    factor = m.scale(sum(units))
    parts = [u * factor for u in units]
    w = sum(parts)
    d = m.account(w)
    # Same gross equity denominator in each sleeve isolates exactly the effect of trade crossing.
    gross = dot(w, m.r)
    separate = sum(m.trades(p, gross)[0] for p in parts)
    d["naive_turnover"] = separate.sum(1)
    d["naive_fees"] = dot(separate, m.fees)
    d["naive_net_return"] = d.gross_return + d.funding_return - d.naive_fees - d.naive_turnover*.0005
    assert (d.turnover <= d.naive_turnover + 1e-12).all()
    for key, part in zip(keys, parts):
        d["allocated_vol_" + key] = m.risk(part)
    return w, d


def comparison(d, bps):
    result = metrics(d, 9, bps)
    naive = metrics(d.assign(turnover=d.naive_turnover, fees=d.naive_fees), 9, bps)
    result.update(naive_net_sharpe=naive["net_sharpe"], naive_cumulative_return=naive["cumulative_return"],
                  annual_turnover_saved=naive["annual_turnover"] - result["annual_turnover"],
                  fees_saved=naive["fees_return"] - result["fees_return"],
                  slippage_saved=naive["slippage_return"] - result["slippage_return"])
    return result


def main():
    OUT.mkdir(exist_ok=True)
    paths = [ROOT / folder / (PIT+"_weights.npz") for folder in (XS_DIR, TS_DIR)]
    paths += [ROOT / PAIRS_DIR / filename for filename in
              ("daily_leg_weights.parquet", "daily_portfolio_state.parquet")]
    paths += [ROOT / folder / "study_manifest.json" for folder in (XS_DIR, TS_DIR, PAIRS_DIR)]
    m = Market(PIT, pairs=True)
    sleeves = load(m, paths)
    books, states = {}, {}
    for name, keys in BOOKS.items():
        books[name], states[name] = combine(m, sleeves, keys)
    # Spot price benchmark. Buy and hold from the start, no perpetual carry.
    btc = pd.DataFrame(index=m.index)
    for key in ["btc_return", "gross_return", "net_return", "naive_net_return"]:
        btc[key] = m.btc
    for key in ["fees", "slippage", "turnover", "terminal_turnover", "funding_return", "naive_fees", "naive_turnover"]:
        btc[key] = 0.
    btc["gross_exposure"] = btc["net_exposure"] = btc["active_symbols"] = 1
    states["btc_buy_hold"] = btc
    summary, breakdown, stress = [], [], []
    for name, d in states.items():
        summary.append(dict(strategy=name, **comparison(full(d), 5)))
        breakdown.extend(dict(strategy=name, regime=k, **comparison(f, 5)) for k, f in windows(d))
        stress.extend(dict(strategy=name, slippage_bps=b, **comparison(full(d), b)) for b in BPS)
    corr = pd.DataFrame({key: full(states[name]).net_return for key, name in zip(
        ["XS", "TS_sym", "TS_asym_carry", "Pairs", "BTC"],
        ["xs_only", "ts_sym_only", "ts_asym_carry_only", "pairs_only", "btc_buy_hold"])})
    corr.corr().to_csv(OUT / "sleeve_correlations.csv")
    save(OUT, "combined_summary", summary)
    pd.DataFrame(breakdown).to_csv(OUT / "regime_breakdown.csv", index=False)
    pd.DataFrame(stress).to_csv(OUT / "slippage_sensitivity.csv", index=False)
    daily = pd.concat(states, names=["strategy", "timestamp"]).reset_index()
    daily.to_parquet(OUT / "daily_state.parquet", compression="zstd", index=False)
    np.savez_compressed(OUT / "weights.npz", ids=m.ids, dates=m.index.to_numpy(),
                        symbols=np.asarray(m.names), **books)
    write_manifest(OUT, dict(universe=PIT, books=BOOKS, XS=XS, TS_sym=TS, TS_asym_carry=ASYM, pairs=PAIRS,
                             input_hashes={**m.hashes, **{str(p.relative_to(ROOT)): digest(p) for p in paths}},
                             selection_uses_holdout_metrics=False, trials=9,
                             funding_non_zero_pre_2023_10_31=all(
                                 d.loc["2022":"2023-10-30", "funding_return"].abs().sum()>0
                                 for name, d in states.items() if name != "btc_buy_hold"),
                             benchmark="BTC unlevered price return, no perpetual costs or funding",
                             allocation="50:50 inside XS and TS, equal standalone volatility across sleeves",
                             naive="same allocations, sum of separate sleeve returns before crossing trades"))


if __name__ == "__main__":
    main()
