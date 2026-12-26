"""Read-only Phase 5 result checks. Never initialize a production shadow book."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from momo_bot.research.study_metrics import REGIMES
from scripts.phase5 import (ROOT, PIT, STATIC, CUTOFF, BPS, BREAKOUT_TURNOVER, BUFFER, XS_DIR as XS, TS_DIR as TS,
                            PAIRS_DIR as PAIRS, MULTI_DIR as MULTI, Market, breakouts, digest)
from scripts.execute_cross_sectional_v2 import families
from scripts.execute_cross_sectional_trend_study import _ic_horizon_returns


def replay(path, panel, universe, archive):
    """Recompute gross, drift, exit charges and neutrality from prices and saved weights."""
    pit = universe == PIT
    with np.load(path / archive) as a:
        names, ids, dates = list(a["symbols"]), a["ids"], a["dates"]
        op = pd.read_parquet(ROOT / ("inputs_pit_v2/pit_open_prices.parquet" if pit
                                     else "inputs/portfolio_open_prices.parquet"), columns=names)
        close = (pd.read_parquet(ROOT / "inputs_pit_v2/pit_close_prices.parquet", columns=names) if pit
                 else pd.read_pickle(ROOT.parent / "crypto_research_prices_1d.pkl")[names])
        assert np.array_equal(dates, op.index.to_numpy())
        end = op.notna() & op.shift(-1).isna()
        end.iloc[-1] = False
        rows = np.arange(len(op))[:, None]

        def take(x):
            return np.pad(x.to_numpy(), ((0, 0), (0, 1)))[rows, ids]

        ret = take((op.shift(-1).where(~end, close)/op-1).fillna(0))
        terminal = take(end)
        fees = pd.read_csv(ROOT / ("inputs_pit_v2/pit_commission_rates.csv" if pit else
                                   "inputs/commission_rates.csv")).set_index("symbol").loc[names, "taker"]
        fee = np.r_[fees, 0][ids]
        if path.name == XS:
            r = close.pct_change(fill_method=None)
            b = r.rolling(90).cov(r.BTCUSDT).div(r.BTCUSDT.rolling(90).var(), axis=0)
            beta = take(b.shift().fillna(0))
        if path.name == TS:
            btc = close.BTCUSDT
            gate = np.zeros(len(op), bool)
            for fast, slow in [(8, 32), (16, 64)]:
                gate |= (btc.ewm(span=fast, adjust=False).mean() <
                         btc.ewm(span=slow, adjust=False).mean()).shift(fill_value=False).to_numpy()
        dense = np.zeros((len(dates)+1, len(names)+1))
        for label, s in panel.groupby("strategy"):
            if label == "btc_buy_hold":
                continue
            w = a[label]
            assert np.isfinite(w).all()
            gross = (w * ret).sum(1)
            dense[rows+1, ids] = w * (1+ret) * ~terminal / (1+gross[:, None])
            trade = abs(w-dense[rows, ids]) + abs(w)*(1+ret)*terminal
            for values, field in [(w.sum(1), "net_exposure"), (abs(w).sum(1), "gross_exposure"),
                                  (trade.sum(1), "turnover"), ((trade*fee).sum(1), "fees"),
                                  (gross, "gross_return")]:
                np.testing.assert_allclose(values[-len(s):-1], s[field].iloc[:-1], rtol=0, atol=1e-12, err_msg=label)
            if "__beta_neutral__" in label:
                assert np.max(abs((w*beta).sum(1))) < 1e-8
            if "gated_shorts" in label:
                assert w[~gate].min() >= 0
            if "short0" in label:
                assert w.min() >= 0
    print("Price and turnover replay PASS", path.name, universe)


def check_ic_prefix(path):
    """Remove every future admission, including contracts already printing prices."""
    folder = ROOT / "inputs_pit_v2"
    with np.load(path / (PIT + "_weights.npz")) as archive:
        names = archive["symbols"].tolist()
    members = pd.read_parquet(folder / "pit_universe_10m.parquet", columns=names)
    close = pd.read_parquet(folder / "pit_close_prices.parquet", columns=names)
    opens = pd.read_parquet(folder / "pit_open_prices.parquet", columns=names)
    cutoff = pd.Timestamp("2024-12-31")
    keep = members.loc[:cutoff].any()
    assert (~keep).any() and opens.loc[:cutoff, ~keep].notna().any().any()

    def forecast(columns):
        market = SimpleNamespace(c=close[columns], o=opens[columns], members=members[columns])
        values = next(x for family, x in families(market) if family == "xsm_ic20_all5")[BUFFER]
        return pd.DataFrame(values, index=close.index, columns=columns).loc[:cutoff]

    full = forecast(names)
    reduced = forecast(keep.index[keep])
    assert full.loc[:, ~keep].isna().all().all()
    pd.testing.assert_frame_equal(full[reduced.columns], reduced, atol=1e-12, rtol=0)
    live = members & opens.notna() & close.pct_change(fill_method=None).rolling(60).std().shift().notna()
    ranks = full.shift().where(live).rank(axis=1)
    assert ranks.notna().any().any()
    pd.testing.assert_frame_equal(ranks[reduced.columns], reduced.shift().where(live).rank(axis=1),
                                  check_exact=True)
    labels, maturity = _ic_horizon_returns(opens, 20, close)
    recovered = members & opens.shift(-1).notna() & opens.shift(-21).isna() & labels.notna()
    last_refit = pd.date_range(close.index.min(), close.index.max(), freq="QS")[-1]
    usable = recovered & (maturity < close.index.get_loc(last_refit))
    assert usable.LUNAUSDT.sum() == 20 and usable.sum().sum() == 473
    print("XS IC20 prefix PASS through", cutoff.date(), "removed", int((~keep).sum()),
          "max abs diff", (full[reduced.columns]-reduced).abs().max().max(),
          "terminal labels", int(recovered.sum().sum()), "available by last refit",
          int(usable.sum().sum()), "LUNA", int(usable.LUNAUSDT.sum()))


def check_pairs_beta(path, manifest, specs):
    """Rebuild raw lagged betas independently of the strategy and recorded hedges."""
    legs = pd.read_parquet(path / "daily_leg_weights.parquet", filters=[("spec", "in", specs)])
    w = legs.pivot(index=["spec", "timestamp"], columns="symbol", values="weight")
    assert np.isfinite(w).all().all()
    # The archive holds the same closes as the canonical file, which the live refresh rewrites daily.
    close = pd.read_parquet(ROOT / "inputs_pit_v2/pit_close_prices.parquet", columns=list(w.columns))
    close.index = pd.to_datetime(close.index, utc=True)
    returns = close.pct_change(fill_method=None)
    benchmark = returns.BTCUSDT
    variance = benchmark.rolling(90).var()
    base = returns.drop(columns="BTCUSDT")
    beta = base.rolling(90).cov(benchmark).div(variance.where(variance > 1e-12), axis=0).shift()
    expected = pd.MultiIndex.from_product([sorted(specs), close.index], names=w.index.names)
    assert len(specs) == 36 and w.index.equals(expected)
    b = beta.reindex(w.index.get_level_values("timestamp")).to_numpy()
    held = w[base.columns].to_numpy()
    assert np.isfinite(b[held != 0]).all()
    residual = (held * np.nan_to_num(b)).sum(axis=1) + w.BTCUSDT.to_numpy()
    maximum = np.abs(residual).max()
    assert maximum < 1e-8, maximum
    positions = pd.read_parquet(path / "daily_pair_positions.parquet", filters=[("spec", "in", specs)],
                                columns=["spec", "timestamp", "pair", "base_weight", "quote_weight"])
    pair_names = [s.removesuffix("USDT") + "BTC" for s in base.columns]
    positions = positions.pivot(index=["spec", "timestamp"], columns="pair")
    assert positions.index.equals(w.index)
    np.testing.assert_array_equal(positions["base_weight"][pair_names].to_numpy(), held)
    standalone = held * np.nan_to_num(b) + positions["quote_weight"][pair_names].to_numpy()
    assert np.abs(standalone).max() < 1e-8
    print("Pairs raw beta PASS spec-days", len(w), "max abs residual", maximum,
          "max per pair", np.abs(standalone).max())


def check_paxg(path, archive):
    """PAXG is flat until its own history qualifies it."""
    mask = pd.read_parquet(ROOT / "inputs_pit_v2/pit_universe_10m.parquet", columns=["PAXGUSDT"]).PAXGUSDT
    closes = pd.read_parquet(ROOT / "inputs_pit_v2/pit_close_prices.parquet", columns=["PAXGUSDT"]).PAXGUSDT
    first = mask.idxmax()
    assert first.is_month_start and closes.loc[:first - pd.Timedelta(days=1)].notna().sum() >= 90

    with np.load(path / archive) as a:
        assert np.array_equal(a["dates"], mask.index.to_numpy())
        slot = a["ids"] == a["symbols"].tolist().index("PAXGUSDT")
        books = [k for k in a.files if k not in ("ids", "dates", "symbols")]
        held = 0
        for key in books:
            w = np.where(slot, a[key], 0).sum(1)
            assert not w[~mask.to_numpy()].any(), (key, "PAXG held outside its membership")
            held += w.any()
    print("PAXG point in time PASS", path.name, archive, "first eligible", first.date(), "books holding it",
          int(held), "of", len(books))


def check_breakout_turnover():
    """Trade each breakout horizon alone on 2020-21 and compare its round trips with the cost filter's figures."""
    m = Market(PIT)
    rules = breakouts(m)
    vol = m.returns.rolling(60, min_periods=60).std() * np.sqrt(365)
    for study, floor in (("ts", 0), ("xs", .40)):
        v = m.pack(vol.clip(lower=floor).shift())
        for control, expected in BREAKOUT_TURNOVER[study].items():
            found = []
            for j in range(rules.shape[2]):
                f = m.pack(pd.DataFrame(rules[:, :, j]).shift())
                valid = m.live & np.isfinite(f) & (v > 0)
                unit = np.divide(1, v, out=np.zeros_like(v), where=valid)
                if study == "ts":
                    w = m.control(unit * f / 200, valid, control, normal=unit / 20)
                else:
                    rank = pd.DataFrame(np.where(valid, f, np.nan)).rank(axis=1, pct=True)
                    w = m.control(unit * rank.sub(rank.mean(axis=1), axis=0).to_numpy(), valid, control,
                                  exposure=valid.astype(float))
                d = m.account(w).loc["2020-01-01":"2021-12-30"]
                found.append(d.turnover.mean() * 365 / (2 * d.gross_exposure.mean()))
            np.testing.assert_allclose(found, expected, atol=.051, rtol=0, err_msg=f"{study} {control}")
    print("Breakout turnover PASS, cost filter figures match the 2020-21 books")


def check(name):
    path = ROOT / name
    manifest = json.loads((path / "study_manifest.json").read_text())
    assert manifest["cutoff"][:10] == CUTOFF and manifest["funding_non_zero_pre_2023_10_31"]
    files = [f for f in path.iterdir() if f.suffix in (".parquet", ".csv")]
    for f in files:
        if f.suffix == ".parquet":
            assert pq.ParquetFile(f).metadata.num_rows > 0, f
        else:
            assert len(pd.read_csv(f, nrows=1)), f
    summary = {PAIRS:"portfolio_summary", MULTI:"combined_summary"}.get(name, "summary")
    df = pd.read_parquet(path / (summary + ".parquet"))
    assert len(df) and np.isfinite(df.net_sharpe).all() and df.days.eq(1815).all()
    reg = pd.read_csv(path / "regime_breakdown.csv")
    assert set(reg.regime) == set(REGIMES)
    stress = pd.read_csv(path / "slippage_sensitivity.csv")
    assert np.isfinite(stress.net_sharpe).all()
    keys = ["spec"] if name == PAIRS else (["universe","strategy"] if name in [XS, TS] else ["strategy"])
    assert stress.groupby(keys).slippage_bps.apply(lambda x: sorted(x)==list(BPS)).all()
    d = pd.read_parquet(path / ("daily_portfolio_state.parquet" if name in [TS, PAIRS] else "daily_state.parquet"))
    d.timestamp = pd.to_datetime(d.timestamp, utc=True).dt.tz_localize(None)
    assert not d.duplicated(keys + ["timestamp"]).any()
    assert d.timestamp.max() == pd.Timestamp(CUTOFF)
    cutoff = d.timestamp.eq(CUTOFF)
    for col in ["gross_return", "net_return"]:
        assert d[col].isna().equals(cutoff)
    np.testing.assert_allclose(d.net_return, d.gross_return - d.fees - d.slippage + d.funding_return, atol=1e-13)
    early = d[d.timestamp.between("2022-01-01", "2023-10-30")]
    nonzero = early.funding_return.ne(0).sum()
    assert nonzero
    if name in (XS, TS):
        assert not manifest["selection_uses_holdout_metrics"]
        assert manifest["max_pairwise_slot_correlation"] < .90
        stitched = pd.read_parquet(path / ("rolling_stitched_metrics.parquet" if name==XS else "stitched_oos_metrics.parquet"))
        assert len(stitched)==6 and np.isfinite(stitched.net_sharpe).all()
        fold = pd.read_parquet(path / "outer_fold_metrics.parquet")
        assert len(fold)==30 and np.isfinite(fold.net_sharpe).all()
        ledger = pd.read_csv(path / "rolling_selection_ledger.csv")
        groups = ledger.groupby(["variant","fold"])
        assert len(groups)==10 and groups.selected.sum().eq(3).all() and groups.argmax.sum().eq(1).all()
        for f in manifest["outer_folds"]:
            assert (pd.Timestamp(f["test_start"])-pd.Timestamp(f["cutoff"])).days==2
            assert (pd.Timestamp(f["cutoff"])-pd.Timestamp(f["train_start"])).days==729
        assert d.loc[d.universe==PIT, "terminal_turnover"].sum()>0
        print(name, "folds=10, max training corr", manifest["max_pairwise_slot_correlation"],
              "min active", manifest["min_active_symbols"], "terminal exits (book-days)", int(d.terminal_turnover.gt(0).sum()))
        for universe in [PIT, STATIC]:
            panel = d[d.universe==universe]
            replay(path, panel, universe, universe + "_weights.npz")
            check_paxg(path, universe + "_weights.npz")
    if name == XS:
        assert len(df)==72 and df.trials.eq(36).all()
        check_ic_prefix(path)
        dn = d.loc[d.neutrality=="dollar_neutral","net_exposure"].abs().max()
        beta = d.loc[d.neutrality=="beta_neutral","neutrality_residual"].abs().max()
        assert dn<1e-10 and beta<1e-8
        print("XS max abs net", dn, "max abs beta", beta)
    if name == PAIRS:
        assert len(df)==72 and len(stress)==288
        check_pairs_beta(path, manifest, df.loc[df.hedge_mode.eq("beta_neutral"), "spec"].tolist())
        pairs = pd.read_csv(path / "pair_summary.csv")
        assert len(pairs)==360 and set(pairs.pair)=={"ETHBTC","SOLBTC","XRPBTC","HYPEBTC","ZECBTC"}
        hype = pd.read_parquet(path / "daily_pair_positions.parquet", filters=[("pair","==","HYPEBTC")],
                               columns=["timestamp","held_weight","spec"])
        first = hype[hype.held_weight!=0].groupby("spec").timestamp.min()
        assert len(first)==72 and first.min()>=pd.Timestamp("2025-05-30",tz="UTC")+pd.Timedelta(days=61)
        dn = d.loc[d.spec.str.contains("__dollar_neutral__"), "net_exposure"].abs().max()
        assert dn < 1e-12
        assert (d.turnover <= d.standalone_turnover+1e-12).all()
        np.testing.assert_allclose(d.standalone_fees - d.fees, (d.standalone_turnover - d.turnover)*.0005, atol=1e-14)
        assert (df.btc_netting_fee_savings>0).all()
        print("Pairs 72 x 4, five pairs, first HYPE", first.min(), "max abs net", dn, "BTC cost reconciliation PASS")
    if name==MULTI:
        for key, value in manifest["input_hashes"].items():
            base = ROOT.parent if Path(key).parts[0] == ROOT.name else ROOT
            assert digest(base / key) == value, key
        print("Multi-sleeve input hashes PASS", len(manifest["input_hashes"]))
        replay(path, d, PIT, "weights.npz")
        check_paxg(path, "weights.npz")
        assert len(df)==10 and (d.naive_turnover+1e-12>=d.turnover).all()
        assert d.gross_exposure.max() < 2+1e-10
        assert d.ex_ante_vol.max() <= .15+1e-10
        assert df.loc[df.strategy.str.startswith("three_"),"fees_saved"].gt(0).all()
    print(f"PASS {name} files={len(files)} headlines={len(df)} nonfinite_SR=0 early_funded_rows={nonzero} cutoff_NaNs={cutoff.sum()}")


if __name__ == "__main__":
    check_breakout_turnover()
    for study in (XS, TS, PAIRS, MULTI):
        check(study)
