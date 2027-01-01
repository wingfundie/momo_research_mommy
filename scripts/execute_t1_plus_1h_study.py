"""Offline T+1 execution study. Run from the repository root with Python."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from momo_bot.research import carver_v4 as v
from scripts import execute_carver_v4_study as prior
from scripts import phase5 as p

OUT = prior.OUT / "t1_plus_1h"
EXEC = prior.OUT / "exec_0100utc"
REPORT = p.ROOT.parents[1] / "reports/t1_plus_1h_execution_report/data"
WINDOWS = {k: x for k, x in prior.WINDOWS.items() if k != "requested_jan_sep"}
DAYS = {k: len(pd.date_range(*span)) for k, span in WINDOWS.items()}
BASES = ("t1_1h", "t1_vwap", "t1_00", "t2_00")
COSTS = ("flat5", "tiered")
SCENARIOS = [f"{b}_{c}" for b in BASES for c in COSTS]
PRIMARY = "t1_1h_flat5"
ARCHITECTURES = dict(
    raw_dn=("raw_conviction", "dollar_neutral", 25),
    daily_dn=("daily_normalized", "dollar_neutral", 25),
    blend10_dn=("blended_vol_buffered", "dollar_neutral", 10),
    blend25_dn=("blended_vol_buffered", "dollar_neutral", 25),
    daily_ratio=("daily_normalized", "vol_ratio", 25),
    blend10_ratio=("blended_vol_buffered", "vol_ratio", 10),
    blend25_ratio=("blended_vol_buffered", "vol_ratio", 25))
TIMING = [*("v3_"+k for k in prior.BOOKS), "comb_classic5_two", "comb_classic5_three",
          "comb_ex_fast5_two", "bo_full6_two", "bo_xs_rank_full6", "ew_full6_two",
          "pairs_blend10_ratio_15"]
CURVES = ["v3_two", "comb_classic5_two", "comb_classic5_three", "comb_classic5_hybrid_pairs10",
          "comb_ex_fast5_two", "bo_full6_two", "bo_classic5_two", "ew_full6_two", "carver_strict_two",
          "pairs_blend10_ratio_10", "pairs_blend10_ratio_15"]
DELTAS = [
    ("bo_full6_two", "ew_full6_two"), ("bo_classic5_two", "ew_classic5_two"),
    ("bo_full6_two", "comb_classic5_two"), ("bo_xs_rank_full6", "ew_xs_rank_full6"),
    ("comb_ex_fast5_two", "comb_classic5_two"), ("comb_full6_two", "comb_classic5_two"),
    ("bo_ex_fast5_two", "bo_classic5_two"), ("ew_ex_fast5_two", "ew_classic5_two"),
    ("comb_cont_classic5_two", "comb_classic5_two"), ("comb_cont_ex_fast5_two", "comb_ex_fast5_two"),
    ("comb_classic5_two", "v3_two"), ("comb_ex_fast5_two", "v3_two"),
    ("bo_full6_two", "v3_two"), ("pairs_blend10_ratio_15", "v3_pairs")]
SUBSETS = ("mid_3", "ex_fast_4", "ex_fast_5", "classic_5", "full_6")
CONT = ("classic_5", "ex_fast_5", "full_6")
log = prior.log


def snapshot():
    # The original snapshot excludes the entire v4 directory. Protect its other contents too.
    state = prior.snapshot()
    for path in prior.OUT.rglob("*"):
        if path != OUT and OUT not in path.parents:
            s = path.stat()
            state[str(path.relative_to(p.ROOT))] = (s.st_mtime_ns, s.st_size)
    return state


def short(subset):
    return "".join(subset.rsplit("_", 1))


def forward_at_open(m, prices):
    opened = prices.notna()
    later = opened.iloc[::-1].cummax().iloc[::-1].shift(-1, fill_value=False)
    terminal = opened & ~later & m.o.shift(-1).isna() & m.c.notna()
    terminal.iloc[-1] = False
    levels = prices.ffill()
    return levels.shift(-1).mask(terminal, m.c) / levels - 1


class Study(prior.Study):
    def __init__(self):
        super().__init__()
        m = self.m
        self.aliases = {}
        self.loo = {}
        self.weights = {}
        self.sleeves = {}
        self.pair_units = {}
        self.prices = {}
        self.coeffs = {}
        self.coverage = {}
        self.inputs = dict(m.hashes)
        manifest = EXEC / "exec_0100utc_manifest.json"
        archive = json.loads(manifest.read_text(encoding="utf-8"))
        for path in (manifest, prior.PIT/"pit_quote_volume.parquet",
                     prior.ARCH/"weights.npz", prior.ARCH/"daily_state.parquet"):
            self.inputs[str(path.relative_to(p.ROOT.parent))] = p.digest(path)
        for name, sha in archive["input_sha256"].items():
            assert self.inputs[str((prior.PIT/name).relative_to(p.ROOT.parent))] == sha
        events = pd.read_parquet(prior.PIT/"pit_funding_events.parquet")
        for basis, name, cutoff in (("t1_1h", "pit_exec_0100utc_open.parquet", 1),
                                    ("t1_vwap", "pit_exec_0000_0100utc_vwap.parquet", 0)):
            path = EXEC / name
            sha = p.digest(path)
            assert sha == archive["parquets"][name]["sha256"]
            self.inputs[str(path.relative_to(p.ROOT.parent))] = sha
            prices = self.prices[basis] = pd.read_parquet(path).reindex_like(m.o)
            assert (prices.dropna(how="all").min() > 0).all()
            missing = m.members & prices.isna()
            assert not missing.to_numpy().any()
            legs = list(v.PAIR_SYMBOLS)
            self.coverage[basis] = dict(member_days=int(m.members.sum().sum()), missing_members=0,
                missing_leg_opens=int((m.o[legs].notna() & prices[legs].isna()).sum().sum()))
            self.coeffs[basis] = v.build_shifted_funding_coefficients(
                m.c, events, exec_prices=prices.ffill(), cutoff_hour=cutoff)
        # Only the final trade buffer uses this forward panel. Keep m.forward intact
        # for midnight accounting, and the original component controls for comparability.
        self.buffer_study = copy.copy(self)
        self.buffer_study.m = copy.copy(m)
        self.buffer_study.m.forward = forward_at_open(m, self.prices["t1_1h"])
        self.missing = (self.prices["t1_1h"].isna() | self.prices["t1_vwap"].isna()).to_numpy()
        self.writer = None
        log("shifted funding ready", self.coverage)

    def account(self, panel, basis):
        if basis in self.prices:
            same, boundary = self.coeffs[basis]
            return v.dense_account_at_execution_prices(
                self.m, panel, self.prices[basis], cutoff_hour=int(basis == "t1_1h"),
                same_funding=same, boundary_funding=boundary, execution_lag=0, slippage_bps=self.slip)
        return v.dense_account(self.m, panel, execution_lag=int(basis == "t2_00"), slippage_bps=self.slip)

    def anchor(self):
        archived = pd.read_parquet(prior.ARCH/"daily_state.parquet").pivot(
            index="timestamp", columns="strategy", values="net_return")
        for suffix, name in prior.BOOKS.items():
            key = "v3_"+suffix
            if suffix == "btc":
                w = self.m.pack(pd.DataFrame({"BTCUSDT": 1.}, index=self.m.index).reindex(
                    columns=self.m.names, fill_value=0.))
            else:
                w = self.m.load(prior.ARCH/"weights.npz", name)
            self.evaluate(key, w, None if suffix == "btc" else .15)
            replay = self.daily[key]["t1_00_flat5"].net_return
            pd.testing.assert_index_equal(replay.index, archived.index, check_names=False)
            np.testing.assert_allclose(replay, archived[name], rtol=0, atol=1e-12)
            self.parity[name] = (replay-archived[name]).abs().max()
        log("parity", self.parity)

    def evaluate(self, key, w, target=.15, cap=2):
        assert key not in self.results
        panel = self.dense(w)
        btc = key == "v3_btc"
        assert np.isfinite(w).all() and abs(w).sum(axis=1).max() <= cap + 1e-10
        if not btc:
            assert not (panel.to_numpy()[self.missing] != 0).any(), key
        self.weights[key] = hashlib.sha256(w.tobytes()).hexdigest()
        result = self.results[key] = dict(target=target, gross_cap=cap)
        self.daily[key] = {}
        frames = []
        for basis in BASES:
            d = self.account(panel, basis)
            if btc:
                prices = self.prices.get(basis, self.m.o).BTCUSDT
                d["gross_return"] = d["net_return"] = prices.shift(-1)/prices - 1
                d[["turnover", "terminal_turnover", "fees", "slippage", "funding_return"]] = 0.
                d["gross_exposure"] = d["net_exposure"] = prices.notna().astype(float)
                d["active_symbols"] = prices.notna().astype(int)
            for cost, frame in (("flat5", prior.flat(d, 5)), ("tiered", d)):
                label = f"{basis}_{cost}"
                frame["vol60"] = frame.net_return.rolling(60).std()*np.sqrt(365)
                self.daily[key][label] = frame[["net_return"]].copy()
                f = frame.loc["2020":"2026-12-20"].copy()
                assert np.isfinite(f.net_return).all() and (f.net_return > -1).all(), (key, label)
                result[label] = {name: prior.metrics(f.loc[a:b], target, cap)
                                 for name, (a, b) in WINDOWS.items()}
                assert all(result[label][k]["days"] == n for k, n in DAYS.items())
                if basis == "t1_1h" and cost == "tiered" and key in self.curve_keys:
                    curve = self.curves[key] = {"tiered": result[label]["full"]}
                    for bps in (0, 2, 5, 10, 15, 25):
                        temp = prior.flat(frame, bps)
                        temp["vol60"] = temp.net_return.rolling(60).std()*np.sqrt(365)
                        curve[str(bps)] = prior.metrics(temp.loc[slice(*WINDOWS["full"])], target, cap)
                    assert curve["5"] == result[PRIMARY]["full"]
                group = f.index.year >= 2022
                f["equity"] = (1+f.net_return).groupby(group).cumprod()
                f["drawdown"] = f.equity/f.equity.groupby(group).cummax().clip(lower=1)-1
                frames.append(f.assign(book=key, scenario=label))
        table = pa.Table.from_pandas(pd.concat(frames).rename_axis("date").reset_index(), preserve_index=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(OUT/"daily_diagnostics.parquet", table.schema, compression="zstd")
        self.writer.write_table(table)
        if len(self.results) % 10 == 0:
            log(len(self.results), key)

    def add(self, key, legs, buffer=10, pct=15, cap=2, dn=False):
        w = self.buffer_study.book(legs, buffer/100, pct/100, cap, dn)
        self.evaluate(key, w, pct/100, cap)

    def pair(self, name, pct=15, cap=2, omit=None):
        mode, hedge, band = ARCHITECTURES[name]
        panel = v.build_isolated_pairs_sleeve(
            self.m.c, self.prices["t1_1h"], sizing_mode=mode, hedge_mode=hedge,
            vol_target=pct/100, gross_cap=cap, buffer_frac=band/100,
            active_pairs=tuple(x for x in prior.PAIRS if x != omit))
        assert tuple(panel.columns) == v.PAIR_SYMBOLS
        if omit:
            assert panel[omit[:-3]+"USDT"].eq(0).all()
        return self.m.pack(panel.reindex(columns=self.m.names, fill_value=0.))

    def pairs(self):
        for name in ARCHITECTURES:
            for pct in (prior.TARGETS if name == "blend10_ratio" else (10, 15) if name == "daily_dn" else (15,)):
                for cap in ((2, 3) if name == "blend10_ratio" else (2,)):
                    key = f"pairs_{name}_{pct}" + ("_3x" if cap == 3 else "")
                    w = self.pair(name, pct, cap)
                    self.evaluate(key, w, pct/100, cap)
                    if name == "blend10_ratio":
                        self.pair_units[pct, cap] = self.unit(w)
                        self.sweeps.setdefault("pairs_blend10_ratio", []).append(key)
                    if cap == 2:
                        self.aliases[key+"_2x"] = key
                        if pct == 15:
                            self.aliases["pairs_"+name] = key
                        if name in ("daily_dn", "blend10_ratio") and pct in (10, 15):
                            self.loo[key] = []
                            for omit in prior.PAIRS:
                                ex = key+"_ex_"+omit
                                self.evaluate(ex, self.pair(name, pct, cap, omit), pct/100)
                                self.loo[key].append(ex)
        self.ratio = self.pair_units[15, 2]
        log("isolated pairs complete")

    def prepare(self):
        for tag in ("bo", "ew"):
            for subset in v.BREAKOUT_LENGTH_SUBSETS:
                for sleeve in ("xs_rank", "xs_cont", "ts", "two_rank", "three_rank"):
                    key = f"{tag}_{sleeve}_{subset}"
                    self.aliases[f"{tag}_{sleeve}_{short(subset)}"] = key
                    if sleeve.endswith("_rank") and not sleeve.startswith("xs"):
                        self.aliases[f"{tag}_{short(subset)}_{sleeve.split('_')[0]}"] = key
        self.curve_keys = {self.aliases.get(k, k) for k in CURVES}

    def forecasts_and_books(self):
        m = self.m
        self.rules = dict(breakout=v.compute_breakout_forecasts(m.c),
                          ewmac=v.compute_ewmac_forecasts(m.c, self.blend))
        self.masks = {f: v.compute_rule_eligibility(
            m.c, self.blend, f, active_pit=m.members, fee_rate=m.commission.taker,
            slippage_bps=5., turnover_basis="one_way") for f in self.rules}
        for family, subsets, tag in (("breakout", v.BREAKOUT_LENGTH_SUBSETS, "bo"),
                                     ("ewmac", v.EWMAC_LENGTH_SUBSETS, "ew")):
            for rule, forecast in self.rules[family].items():
                name = f"{rule}d" if tag == "bo" else f"{rule[0]}_{rule[1]}"
                self.family(tag, name, {family: {rule: forecast}}, single=True)
            for name in subsets:
                self.family(tag, name, {family: v.select_forecast_subset(self.rules[family], family, name)})
            log(family, "complete")
        self.combined()

    def forecast(self, key, rules):
        fc, diag = v.combine_forecasts_hierarchical(rules, eligibility=self.masks)
        self.forecasts[key] = diag.loc[slice(*WINDOWS["full"])].mean().to_dict()
        return fc

    def continuous(self, fc):
        x = v.compute_continuous_demeaned_xs(fc, self.m.members)
        return self.unit(self.component(x, self.blend, "dn"))

    def family(self, tag, name, rules, single=False):
        fc = self.forecast(f"{tag}_{name}", rules)
        rank = self.component(fc, self.blend, "rank")
        xs, cont = self.unit(rank), self.continuous(fc)
        ts = self.unit(self.component(fc, self.blend, "legacy_ts"))
        self.add(f"{tag}_ts_{name}", [ts])
        self.add(f"{tag}_xs_rank_{name}", [xs], dn=True)
        self.add(f"{tag}_xs_cont_{name}", [cont], dn=True)
        if single:
            return
        self.add(f"{tag}_two_rank_{name}", [xs, ts])
        self.add(f"{tag}_three_rank_{name}", [xs, ts, self.ratio])
        if name in CONT:
            self.add(f"{tag}_two_cont_{name}", [cont, ts])
        if (tag, name) in (("bo", "classic_5"), ("bo", "full_6"), ("ew", "full_6")):
            self.sweep_book(f"{tag}_{short(name)}_two", [xs, ts], (2, 3))
        if name in SUBSETS:
            self.sleeves[tag, name] = rank

    def hybrid(self, legs, pct):
        # Strategy 28 as in prior.Study.sweep. Limit relative budget and
        # pre-netting allocated forecast risk before the final buffer.
        base, u = sum(legs), self.pair_units[10, 2]
        budget = 10/pct
        b = np.full(len(u), budget)
        for _ in range(24):
            b = np.minimum(b, budget*self.m.risk(base+b[:, None]*u))
        return [base, b[:, None]*u]

    def sweep_book(self, name, legs, caps, mode="two"):
        keys = self.sweeps[name] = []
        for cap in caps:
            for pct in prior.TARGETS:
                key = f"{name}_{pct}_{cap}x"
                if (pct, cap) == (15, 2):
                    base = self.aliases.get(name, name)
                    self.aliases[key] = base
                    keys.append(base)
                    continue
                parts = legs
                if mode == "three":
                    parts = [*legs, self.pair_units[pct, cap]]
                elif mode == "hybrid_pairs10":
                    parts = self.hybrid(legs, pct)
                self.add(key, parts, pct=pct, cap=cap)
                keys.append(key)

    def combined(self):
        for name in SUBSETS:
            tag = "comb_"+short(name)
            fc = self.forecast(tag, {f: v.select_forecast_subset(x, f, name) for f, x in self.rules.items()})
            ts = self.unit(self.component(fc, self.blend, "legacy_ts"))
            # v4 rank XS omits 2/8 when present. Never drop 4/16 from an already trimmed set.
            rank_name = {"classic_5": "ex_fast_4", "full_6": "ex_fast_5"}.get(name, name)
            xs = self.unit(self.sleeves["ew", rank_name] + self.sleeves["bo", name])
            legs = [xs, ts]
            self.add(tag+"_xs", [xs], dn=True)
            self.add(tag+"_ts", [ts])
            for mode, parts in (("two", legs), ("three", [*legs, self.ratio])):
                key = tag+"_"+mode
                self.add(key, parts)
                if name == "classic_5":
                    for band in (0, 15, 25):
                        self.add(f"{key}_buf{band}", parts, buffer=band)
                    self.sweep_book(key, legs, (2,), mode)
                elif name == "ex_fast_5":
                    self.sweep_book(key, legs, (2, 3), mode)
            if name != "mid_3":
                key = tag+"_hybrid_pairs10"
                self.add(key, self.hybrid(legs, 15))
                if name == "classic_5":
                    self.sweep_book(key, legs, (2,), "hybrid_pairs10")
            if name in CONT:
                prefix = "comb_cont_"+short(name)
                cont = self.continuous(fc)
                self.add(prefix+"_xs", [cont], dn=True)
                self.add(prefix+"_two", [cont, ts])
                self.add(prefix+"_three", [cont, ts, self.ratio])
            if name == "full_6":
                self.benchmarks(xs, ts, fc)
            log(tag, "complete")

    def benchmarks(self, xs, ts, fc):
        m = self.m
        norm = v.compute_normalized_prices(m.returns, self.blend, m.members)
        macro = v.compute_strategy18_index_forecast(norm.index_price)
        mixed = (.8*fc).add(.2*macro, axis=0).where(m.members)
        macro_ts = self.unit(self.component(mixed, self.blend, "legacy_ts"))
        self.add("comb_full6_plus_s18_ts", [macro_ts])
        self.add("comb_full6_plus_s18_two", [xs, macro_ts])
        elig = v.compute_rule_eligibility(m.c, self.blend, "xs", active_pit=m.members,
                                          fee_rate=m.commission.taker)
        for mode, label in (("raw", "unprojected"), ("dn", "dn")):
            cross = v.compute_strategy19_xs_forecasts(norm.relative_prices, m.members,
                                                       eligibility=elig, demean=mode == "dn")
            s19 = self.unit(self.component(cross, self.blend, mode))
            self.add("carver_strict_xs_"+label, [s19], dn=mode == "dn")
        self.add("carver_strict_ts", [ts])
        self.add("carver_strict_two", [s19, ts])
        self.add("carver_strict_three", [s19, ts, self.ratio])

    def export(self):
        assert len(self.results) == 6 + 35 + 2*56 + 46 + 44, len(self.results)
        assert all(k in self.results for k in self.aliases.values())
        assert set(self.curves) == self.curve_keys
        daily = pd.DataFrame({(k, label): d.net_return for k, labels in self.daily.items()
                              for label, d in labels.items()}).loc["2020":"2026-12-20"]
        daily = daily.rename_axis(index="date", columns=["book", "scenario"])
        daily.to_parquet(OUT/"daily_returns.parquet", compression="zstd")
        pd.testing.assert_frame_equal(daily, pd.read_parquet(OUT/"daily_returns.parquet"), check_freq=False)
        summary = pd.DataFrame([dict(book=k, scenario=label, window=window, target=x["target"],
                                     gross_cap=x["gross_cap"], **x[label][window])
                                for k, x in self.results.items() for label in SCENARIOS for window in WINDOWS])
        summary.to_parquet(OUT/"summary.parquet", index=False, compression="zstd")
        pd.testing.assert_frame_equal(summary, pd.read_parquet(OUT/"summary.parquet"))
        assert pq.ParquetFile(OUT/"daily_diagnostics.parquet").metadata.num_rows == daily.size
        return daily


def bootstrap(daily, aliases):
    """Reuse identical paired circular draws across comparisons in each window."""
    jobs = {}
    for cost in COSTS:
        for name in TIMING:
            k = aliases.get(name, name)
            for a, b in (("t1_1h", "t1_00"), ("t1_vwap", "t1_00"), ("t2_00", "t1_1h"), ("t2_00", "t1_00")):
                jobs["timing", cost, name, a+" - "+b] = ((k, a+"_"+cost), (k, b+"_"+cost))
        for a, b in DELTAS:
            jobs["strategy", cost, a+" - "+b, "t1_1h"] = tuple(
                (aliases.get(x, x), "t1_1h_"+cost) for x in (a, b))
    cols = list(dict.fromkeys(col for pair in jobs.values() for col in pair))
    result = {}
    for window in ("full", "design", "confirmation"):
        sample = daily.loc[slice(*WINDOWS[window]), cols]
        a = sample.to_numpy()
        n = len(a)
        rng = np.random.default_rng(42)
        days = np.arange(n)
        draws = np.empty((4000, len(cols)))
        for i in range(0, 4000, 100):
            restart = rng.random((100, n)) < .05
            start = np.maximum.accumulate(np.where(restart, days, 0), axis=1)
            offsets = rng.integers(n, size=start.shape)
            ids = (days + np.take_along_axis(offsets, start, axis=1)) % n
            counts = np.array([np.bincount(row, minlength=n) for row in ids], dtype=float)
            means = counts@a/n
            draws[i:i+100] = means*np.sqrt(365)/np.sqrt((counts@(a*a)-n*means**2)/(n-1))
        sr = a.mean(axis=0)/a.std(axis=0, ddof=1)*np.sqrt(365)
        rows = result[window] = []
        for (kind, cost, book, contrast), (left, right) in jobs.items():
            l, r = cols.index(left), cols.index(right)
            low, high = np.percentile(draws[:, l]-draws[:, r], [2.5, 97.5])
            rows.append(dict(kind=kind, cost=cost, book=book, contrast=contrast,
                             left=left, right=right, delta=sr[l]-sr[r], low=low, high=high))
        ref = v.paired_bootstrap_sharpe_diff(sample[rows[0]["left"]], sample[rows[0]["right"]])
        for field, value in ref.items():
            np.testing.assert_allclose(rows[0][field], value, atol=1e-12, rtol=0)
    return result


NOTES = [
    "Signals use prior daily closes, quarterly one-way eligibility at 5 bps plus PIT taker fees, "
    "dynamic FDM and 70/30 blended volatility. The covariance estimate excludes the trade day.",
    "The v4 inner controls are unchanged. New final buffers and isolated pairs drift at 01:00 UTC. "
    "The same targets are priced on each basis. Midnight is a timing reference, with a further one-day lag for T+2.",
    "Paired funding through 01:00 belongs to the prior position for 01:00 fills. For first-hour VWAP only "
    "midnight funding belongs to the prior position. Missing intraday prices are never used for new fills.",
    "Flat5 charges 5 bps per side plus taker fees. Tiered slippage uses prior 30-day quote ADV "
    "at 2/5/12 bps above $500m, from $50m to below $500m, and below $50m. BTC is a costless spot proxy.",
    "Standalone neutral XS uses the v4 5% net deadband after buffering. Combined rank XS omits 2/8. "
    "Full TS and continuous XS include all eligible rules. Strict two uses S19 DN with six-rule TS.",
    "Pairs are hindsight selections. New three-sleeve books use blended vol-ratio pairs with a 10% buffer. "
    "Hybrid limits pre-buffer pair risk to 10% and relative budget to 10 divided by target percent.",
    "Design and confirmation are fixed historical splits. The September windows overlap. "
    "Screening many variants makes apparent winners exploratory. No prospective selection is made.",
    "Returns, volatility and drawdowns are fractions. pct_at_cap is percent. Annual fee and slippage drags "
    "are positive costs, funding is signed. Null denotes undefined metrics. Rolling risk includes prior history.",
    "Bootstrap intervals use 4,000 paired circular stationary draws with 20-day mean runs and seed 42. "
    "Intervals are pointwise, without adjustment for multiple comparisons. Equity resets in January 2022.",
]


def tables(data):
    books = data["books"]
    def sr(k, scenario=PRIMARY, window="full"):
        return books[data["aliases"].get(k, k)][scenario][window]["sharpe"]

    def fmt(x):
        return "n/a" if x is None else f"{x:.6g}" if isinstance(x, float) else str(x)

    def table(title, path, headers, rows):
        lines.extend(["", "### "+title, "", f"Source `{path}`", "", "| "+" | ".join(headers)+" |",
                      "|"+"---|"*len(headers)])
        lines.extend("| "+" | ".join(map(fmt, row))+" |" for row in rows)

    lines = ["# T+1 execution study", "", "## Key Findings & Surprises", "",
             f"- The largest midnight v3 replay error was {max(data['parity'].values()):.3g}.",
             "- Net annualized Sharpe at 5 bps per side follows in order of midnight, 01:00, first-hour VWAP and T+2."]
    for k in ("v3_two", "comb_classic5_two", "bo_full6_two", "ew_full6_two", "comb_ex_fast5_two",
              "comb_classic5_three", "pairs_blend10_ratio_15"):
        ladder = " / ".join(f"{sr(k, b+'_flat5'):.3f}" for b in ("t1_00", "t1_1h", "t1_vwap", "t2_00"))
        lines.append(f"- `{k}` earned {ladder}. At 01:00 the design and confirmation Sharpes were "
                     f"{sr(k, window='design'):.3f} and {sr(k, window='confirmation'):.3f}.")
    for row in data["bootstrap"]["full"]:
        if row["kind"] == "strategy" and row["cost"] == "flat5" and row["book"] in (
                "bo_full6_two - ew_full6_two", "comb_ex_fast5_two - comb_classic5_two",
                "pairs_blend10_ratio_15 - v3_pairs"):
            lines.append(f"- `{row['book']}` at 01:00 had a Sharpe difference of {row['delta']:+.3f} "
                         f"with a 95% interval of [{row['low']:.3f}, {row['high']:.3f}].")
    lines += ["", "## Reading the study", "", *("- "+s for s in data["notes"]),
              "", "All source paths below refer to `verified_metrics.json`. Resolve abbreviated names through "
              "`aliases.<name>` before reading `books` or the daily parquet columns."]
    table("Midnight replay", "parity.<strategy>", ["Strategy", "Maximum absolute daily error"], data["parity"].items())
    table("Timing and historical persistence", "books.<book>.<scenario>.<window>.sharpe",
          ["Book", *SCENARIOS, "01 flat design", "01 flat confirmation"],
          ((k, *(sr(k, label) for label in SCENARIOS), sr(k, window="design"), sr(k, window="confirmation"))
           for k in books))
    table("Mean absolute forecasts", "forecasts.<model>.<family>", ["Model", "Breakout", "EWMAC", "Combined"],
          ((k, x.get("breakout"), x.get("ewmac"), x["combined"]) for k, x in data["forecasts"].items()))
    lines.extend(["", "## Paired differences in annualized Sharpe"])
    for window, rows in data["bootstrap"].items():
        fields = ("kind", "cost", "book", "contrast", "delta", "low", "high")
        table(window, f"bootstrap.{window}[]", fields, ([row[k] for k in fields] for row in rows))
    lines += ["", "## Risk targets and costs"]
    fields = ("sharpe", "ann_vol", "cagr", "max_drawdown", "mean_gross", "pct_at_cap", "annual_turnover")
    table("Volatility sweeps at 01:00", "sweep.<strategy>[] and books.<book>.t1_1h_<cost>.full",
          ["Book", "Target", "Cap", "Cost", *fields],
          ((k, books[k]["target"], books[k]["gross_cap"], c,
            *(books[k]["t1_1h_"+c]["full"][f] for f in fields))
           for keys in data["sweep"].values() for k in keys for c in COSTS))
    table("Isolated pair exclusions", "leave_one_out.<base>[] and books.<book>.t1_1h_flat5.full",
          ["Book", *fields], ((k, *(books[k][PRIMARY]["full"][f] for f in fields))
                              for key, others in data["leave_one_out"].items() for k in [key, *others]))
    fields = list(books["v3_two"][PRIMARY]["full"])
    table("Slippage at 01:00", "cost_curve.<book>.<bps>.<column>", ["Book", "bps", *fields],
          ((k, b, *(curve[b][f] for f in fields)) for k, curve in data["cost_curve"].items()
           for b in ("0", "2", "5", "10", "15", "25", "tiered")))
    for label in SCENARIOS:
        lines += ["", "## "+label]
        for window in WINDOWS:
            table(label+" / "+window, f"books.<book>.{label}.{window}.<column>", ["Book", *fields],
                  ((k, *(x[label][window][f] for f in fields)) for k, x in books.items()))
    (REPORT/"tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    parsed = json.loads(path.read_text(encoding="utf-8"))
    assert prior.encode(parsed) == prior.encode(data)
    return parsed


def main():
    started = time.monotonic()
    before = snapshot()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    try:
        study = Study()
        study.prepare()
        try:
            study.anchor()
            study.pairs()
            study.forecasts_and_books()
        finally:
            if study.writer is not None:
                study.writer.close()
        daily = study.export()
        log("daily and summary parquet verified", daily.shape)
        ci = bootstrap(daily, study.aliases)
        assert snapshot() == before, "Frozen archive changed"
        data = dict(windows=WINDOWS, days=DAYS, primary=PRIMARY, scenarios=SCENARIOS,
                    market=study.m.meta, coverage=study.coverage, parity=study.parity,
                    forecasts=study.forecasts, pair_architectures=ARCHITECTURES, pairs=prior.PAIRS,
                    leave_one_out=study.loo, sweep=study.sweeps, aliases=study.aliases,
                    cost_curve={k: study.curves[study.aliases.get(k, k)] for k in CURVES},
                    books=study.results, bootstrap=ci, notes=NOTES, archive_entries_checked=len(before),
                    bootstrap_settings=dict(draws=4000, block=20, seed=42, confidence=.95))
        verified = write_json(REPORT/"verified_metrics.json", data)
        tables(verified)
        files = [OUT/name for name in ("daily_returns.parquet", "daily_diagnostics.parquet", "summary.parquet")]
        files += [REPORT/"tables.md", REPORT/"verified_metrics.json"]
        sources = [Path(x) for x in (__file__, prior.__file__, p.__file__, v.__file__)]
        sources += [Path(v.__file__).with_name(x) for x in ("pairs.py", "portfolio.py")]
        manifest = dict(books=len(study.results), scenarios=SCENARIOS, windows=WINDOWS,
                        primary=PRIMARY, runtime_seconds=time.monotonic()-started, aliases=study.aliases,
                        parity=study.parity, input_sha256=study.inputs, coverage=study.coverage,
                        weight_sha256=study.weights, source_sha256={x.name: p.digest(x) for x in sources},
                        archive_entries_checked=len(before), archive_snapshot_sha256=prior.digest(before),
                        outputs={str(x.relative_to(p.ROOT.parents[1])): dict(bytes=x.stat().st_size, sha256=p.digest(x))
                                 for x in files})
        write_json(OUT/"manifest.json", manifest)
    finally:
        assert snapshot() == before, "Frozen archive changed"
    log("complete", len(study.results), "books", len(before), "frozen entries unchanged")


if __name__ == "__main__":
    main()

