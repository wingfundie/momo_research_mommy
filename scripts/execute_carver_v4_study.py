"""Offline Carver v4 study. All portfolios use the same dense open-to-open ledger."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from momo_bot.research import carver_v4 as v
from scripts import phase5 as p

OUT = p.ROOT / "carver_v4"
REPORT = p.ROOT.parents[1] / "reports/carver_v4_upgrade_report/data"
PIT = p.ROOT / p.GOLD
ARCH = p.ROOT / p.MULTI_DIR
WINDOWS = dict(full=("2022-01-01", "2026-12-20"), design=("2022-01-01", "2024-12-31"),
               confirmation=("2025-01-01", "2026-12-20"), exploratory=("2020-01-01", "2021-12-31"),
               requested_jan_sep=("2026-01-01", "2026-09-14"), requested_sep_dec=("2026-09-15", "2026-12-20"),
               **{k: x for k, x in p.REGIMES.items() if not k.startswith("full")})
BOOKS = dict(xs="xs_only", ts="ts_sym_only", pairs="pairs_only",
             two="two_sleeve_xs_ts_sym", three="three_sleeve_xs_ts_sym_pairs", btc="btc_buy_hold")
TARGETS = (10, 15, 20, 25)
PAIRS = v.CANONICAL_HINDSIGHT_PAIRS
PRIMARY = "t2_flat5"
START = time.monotonic()


def log(*args):
    print(round(time.monotonic()-START, 1), *args, flush=True)


def snapshot():
    return {str(x.relative_to(p.ROOT)): (s.st_mtime_ns, s.st_size)
            for folder in p.ROOT.iterdir() if folder.is_dir() and folder != OUT
            for x in [folder, *folder.rglob("*")] for s in [x.stat()]}


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def metrics(d, target, cap):
    r = v.compute_carver_risk_metrics(d, gross_cap=cap)
    traded = d.turnover.sum()
    r.update(days=len(d), vol_error=r["ann_vol"]-target if target else None,
             rolling60_rmse=np.sqrt(((d.vol60-target)**2).mean()) if target else None,
             breakeven_bps=(d.net_return+d.slippage).sum()*1e4/traded if traded else None,
             mean_abs_net=d.net_exposure.abs().mean())
    return {k: val if val is None or np.isfinite(val) else None for k, val in r.items()}


def flat(d, bps):
    slip = d.turnover*(bps/1e4)
    return d.assign(slippage=slip, net_return=d.gross_return-d.fees-slip+d.funding_return)


class Study:
    def __init__(self):
        self.m = m = p.Market(p.PIT, pairs=True)
        adv = pd.read_parquet(PIT/"pit_quote_volume.parquet")
        assert adv.shape == (2662, 687)
        self.slip = v.compute_tiered_slippage_bps(adv[m.names]).shift(fill_value=12.)
        self.results = {}
        self.daily = {}
        self.cache = {}
        self.shadow = {}
        self.forecasts = {}
        self.parity = {}
        self.curves = {}
        self.vol60 = v.compute_rolling_volatility(m.returns)
        self.blend = v.compute_blended_volatility(m.returns, m.members)
        self.anchors = {}
        self.sweeps = {}
        log("PIT loaded", len(m.names))

    def dense(self, w):
        m = self.m
        a = np.zeros((len(m.index), len(m.names)+1))
        a[m.rows, m.ids] = w
        return pd.DataFrame(a[:, :-1], m.index, m.names)

    def evaluate(self, key, w, target=.15, cap=2, *, curve=False, shadow=None):
        m = self.m
        panel = self.dense(w)
        if shadow:
            self.shadow[shadow] = (key, panel.iloc[-1])
        fingerprint = (hashlib.sha256(w.tobytes()).digest(), target, cap)
        if fingerprint in self.cache:
            source = self.cache[fingerprint]
            self.results[key] = self.results[source]
            self.daily[key] = self.daily[source]
            if curve:
                self.cost_curve(key, target, cap)
            return
        self.cache[fingerprint] = key
        result = self.results[key] = dict(target=target, gross_cap=cap)
        self.daily[key] = {}
        for lag in (1, 0):
            d = v.dense_account(m, panel, execution_lag=lag, slippage_bps=self.slip)
            if key == "v3_btc":
                # Spot benchmark, no initial perpetual trade, fees, or settlements.
                d["gross_return"] = d.btc_return
                d["net_return"] = d.btc_return
                d[["turnover", "fees", "slippage", "funding_return"]] = 0.
            for cost, frame in (("flat5", flat(d, 5)), ("tiered", d)):
                label = f"t{1+lag}_{cost}"
                frame["vol60"] = frame.net_return.rolling(60).std()*np.sqrt(365)
                self.daily[key][label] = frame
                result[label] = {name: metrics(frame.loc[a:b], target, cap)
                                 for name, (a, b) in WINDOWS.items()}
                assert result[label]["full"]["days"] == 1815
                assert frame.loc["2020":"2026-12-20"].net_return.notna().all()
        if curve:
            self.cost_curve(key, target, cap)

    def cost_curve(self, key, target, cap):
        self.curves[key] = {"tiered": self.results[key]["t2_tiered"]["full"]}
        for b in (0, 2, 5, 10, 15, 25):
            f = flat(self.daily[key][PRIMARY], b)
            f["vol60"] = f.net_return.rolling(60).std()*np.sqrt(365)
            self.curves[key][str(b)] = metrics(f.loc[slice(*WINDOWS["full"])], target, cap)

    def anchor(self):
        m = self.m
        archived = pd.read_parquet(ARCH/"daily_state.parquet").pivot(index="timestamp", columns="strategy", values="net_return")
        for k, name in BOOKS.items():
            if k == "btc":
                w = m.pack(pd.DataFrame({"BTCUSDT": 1.}, index=m.index).reindex(columns=m.names, fill_value=0))
            else:
                w = m.load(ARCH/"weights.npz", name)
            self.anchors[k] = w
            key = "v3_"+k
            self.evaluate(key, w, None if k == "btc" else .15, curve=k in ("two", "three"))
            replay = self.daily[key]["t1_flat5"].net_return
            pd.testing.assert_index_equal(replay.index, archived.index, check_names=False)
            np.testing.assert_allclose(replay, archived[name], rtol=0, atol=1e-12)
            self.parity[name] = (replay-archived[name]).abs().max()
        log("parity", self.parity)

    def unit(self, w):
        return w / self.m.risk(w).clip(min=1e-12)[:, None]

    def book(self, legs, buffer=0, target=.15, cap=2., dn=False):
        m = self.m
        raw = sum(legs)
        mult = target/m.risk(raw).clip(min=1e-12)
        mult[~raw.any(axis=1)] = 0
        if not buffer:
            return raw*np.minimum(mult, cap/abs(raw).sum(1).clip(min=1e-12))[:, None]
        base = self.dense(raw)
        active = base.ne(0) & m.o.notna()
        normal = base.abs().sum(axis=1)/active.sum(axis=1).clip(lower=1)
        return m.pack(v.apply_final_layer_buffer(
            base, active, buffer_frac=buffer, avg_abs_weight=active.mul(normal, axis=0),
            vol_multiplier=pd.Series(mult, m.index), vol_deadband=.10,
            xs_net_deadband=.05 if dn else None, forward_returns=m.forward, gross_cap=cap))

    def component(self, forecast, sigma, mode):
        m = self.m
        f = m.pack(forecast.shift())
        vol = m.pack((sigma*np.sqrt(365)).shift())
        valid = m.live & np.isfinite(f) & (vol > 0)
        if mode == "rank":
            ranks = pd.DataFrame(np.where(valid, f, np.nan)).rank(axis=1, pct=True)
            f = ranks.sub(ranks.mean(axis=1), axis=0).to_numpy()
            vol = vol.clip(min=.4)
        raw = np.divide(f, vol, out=np.zeros_like(f), where=valid)
        if mode == "legacy_ts":
            return m.control(.005*raw, valid, p.BUFFER, normal=np.divide(
                .05, vol, out=np.zeros_like(vol), where=valid))
        if mode == "rank":
            return m.control(raw, valid, p.BUFFER, valid.astype(float))
        if mode == "dn":
            raw -= valid*(raw.sum(1)/valid.sum(1).clip(min=1))[:, None]
        return raw

    def signals(self, tag, sigma, n=5):
        m = self.m
        masks = {f: v.compute_rule_eligibility(m.c, sigma, f, active_pit=m.members,
                 fee_rate=m.commission.taker, slippage_bps=5.) for f in ("ewmac", "breakout")}
        old = tag in ("legacy", "one_way")
        if old:
            e = p.signals(m, 60, "ts", "ts")[p.BUFFER]
            b = p.breakouts(m)
            rules = {f: {h: pd.DataFrame(arr[:, :, j], m.index, m.names) for j, h in enumerate(keys)}
                     for f, arr, keys in (("ewmac", e, v.EWMAC_SPEEDS[:5]), ("breakout", b, v.BREAKOUT_HORIZONS[:5]))}

            def avg(f, skip=0, study="ts"):
                if tag == "legacy" and f == "breakout":
                    return pd.DataFrame(p.average(p.signals(m, 60, "bo", study)[p.BUFFER]), m.index, m.names)
                values = [x if tag == "legacy" else x.where(masks[f][h])
                          for h, x in list(rules[f].items())[skip:]]
                return pd.DataFrame(p.average(np.stack(values, axis=2)), m.index, m.names)
            ef, bf = avg("ewmac"), avg("breakout")
            rank_e, rank_b = avg("ewmac", 1), avg("breakout", study="xs")
            combined = (ef+bf)/2
            ts = self.component(ef, sigma, "legacy_ts")+self.component(bf, sigma, "legacy_ts")
        else:
            rules = {"ewmac": dict(list(v.compute_ewmac_forecasts(m.c, sigma).items())[:n]),
                     "breakout": dict(list(v.compute_breakout_forecasts(m.c).items())[:n])}
            combined, diag = v.combine_forecasts_hierarchical(rules, eligibility=masks)
            rank_e = v.combine_forecasts_hierarchical({"ewmac": dict(list(rules["ewmac"].items())[1:])},
                                                     eligibility=masks)[0]
            rank_b = v.combine_forecasts_hierarchical({"breakout": rules["breakout"]}, eligibility=masks)[0]
            ts = self.component(combined, sigma, "legacy_ts")
        xs = self.component(rank_e, sigma, "rank")+self.component(rank_b, sigma, "rank")
        if old:
            diag = pd.DataFrame({k: x.where(m.members).abs().mean(axis=1)
                                 for k, x in dict(ewmac=ef, breakout=bf, combined=combined).items()})
        self.forecasts[tag] = diag.loc[slice(*WINDOWS["full"])].mean().to_dict()
        return self.unit(xs), self.unit(ts), combined


    def candidates(self):
        m = self.m
        pair = self.unit(self.anchors["pairs"])
        self.steps = ["v3", "one_way", "fdm", "blend", "buffer10", "buffer15", "buffer25"]
        for tag, vol in (("legacy", self.vol60), ("one_way", self.vol60), ("fdm", self.vol60), ("blend", self.blend)):
            xs, ts, trend = self.signals(tag, vol)
            log(tag, self.forecasts[tag])
            if tag == "legacy":
                for k, a in (("xs", xs), ("ts", ts)):
                    np.testing.assert_allclose(self.book([a]), self.anchors[k], atol=1e-10, rtol=0)
                continue
            if tag == "fdm":
                rolling = (xs, ts)
            for band in ([0, 10, 15, 25] if tag == "blend" else [0]):
                prefix = f"buffer{band}" if band else tag
                for k, legs in dict(xs=[xs], ts=[ts], two=[xs, ts], three=[xs, ts, pair]).items():
                    self.evaluate(prefix+"_"+k, self.book(legs, band/100, dn=k == "xs"))
        for name, legs in (("rolling60", rolling), ("blended", (xs, ts))):
            self.evaluate("estimator_"+name, self.book(legs, .10))
        _, slow, trend6 = self.signals("strict", self.blend, 6)
        norm = v.compute_normalized_prices(m.returns, self.blend, m.members)
        macro = v.compute_strategy18_index_forecast(norm.index_price)
        mixed = .8*trend6 + .2*pd.DataFrame(np.broadcast_to(macro.to_numpy()[:, None], m.c.shape),
                                            m.index, m.names).where(m.members)
        elig = v.compute_rule_eligibility(m.c, self.blend, "xs", active_pit=m.members,
                                           fee_rate=m.commission.taker)
        cross = {"xs_rank_v4": xs}
        for name, mode in (("xs_cont_demeaned_fdm", "dn"), ("xs_s19_unprojected", "raw"), ("xs_s19_dn", "dn")):
            fc = (v.compute_continuous_demeaned_xs(trend, m.members) if "cont" in name else
                  v.compute_strategy19_xs_forecasts(norm.relative_prices, m.members, eligibility=elig, demean=mode=="dn"))
            self.forecasts[name] = {"combined": fc.abs().mean(axis=1).loc[slice(*WINDOWS["full"])].mean()}
            cross[name] = self.unit(self.component(fc, self.blend, mode))
        trends = dict(ts_5speed=ts, ts_6speed_gated=slow,
                      ts_6speed_plus_s18=self.unit(self.component(mixed, self.blend, "legacy_ts")))
        for k, a in {**cross, **trends}.items():
            self.evaluate(k, self.book([a], .10, dn=k in cross and "unprojected" not in k))
            self.evaluate(k+"_two", self.book([a, ts if k in cross else xs], .10))
        self.strict = (cross["xs_s19_dn"], slow)
        for k, legs in dict(ts=[slow], xs_unprojected=[cross["xs_s19_unprojected"]],
                            xs_dn=[self.strict[0]], two=list(self.strict), three=[*self.strict, pair]).items():
            self.evaluate("carver_strict_"+k, self.book(legs, .10, dn=k=="xs_dn"), curve=k=="two",
                          shadow="carver_strict_two_sleeve_15pct" if k=="two" else None)
        # One design nominee across both families. No retries following the confirmation veto.
        base = self.results["buffer10_two"][PRIMARY]
        checks = {}
        for k in [*cross, *trends]:
            r = self.results[k+"_two"][PRIMARY]
            diff = r["design"]["sharpe"]-base["design"]["sharpe"]
            ratio = r["design"]["annual_turnover"]/base["design"]["annual_turnover"]
            checks[k] = dict(design_delta=diff, turnover_ratio=ratio, eligible=bool(diff >= .10 and ratio <= 1.05))
        nominee = max((k for k in checks if checks[k]["eligible"]), key=lambda k: checks[k]["design_delta"], default=None)
        delta = self.results[nominee+"_two"][PRIMARY]["confirmation"]["sharpe"]-base["confirmation"]["sharpe"] if nominee else None
        choice = nominee if nominee and delta >= 0 else None
        self.selection = dict(rule="Fixed 10% buffer and blended risk. Nominate the largest design two-sleeve T+2 flat5 Sharpe gain >=0.10 with turnover <=105% of baseline. Veto any confirmation Sharpe loss. No runner-up.",
                              checks=checks, nominee=nominee, confirmation_delta=delta,
                              xs=choice if choice in cross else "xs_rank_v4", ts=choice if choice in trends else "ts_5speed")
        self.selected = (cross[self.selection["xs"]], trends[self.selection["ts"]])
        log("selection", self.selection)

    def pair(self, mode, hedge, band, pct, cap, omit=None):
        m = self.m
        panel = v.build_isolated_pairs_sleeve(m.c, m.o, sizing_mode=mode, hedge_mode=hedge,
                    vol_target=pct/100, gross_cap=cap, buffer_frac=band/100,
                    active_pairs=tuple(x for x in PAIRS if x != omit))
        assert set(panel.columns) == set(v.PAIR_SYMBOLS)
        if omit:
            assert panel[omit[:-3]+"USDT"].eq(0).all()
        return m.pack(panel.reindex(columns=m.names, fill_value=0.))

    def sweep(self):
        self.architectures = dict(raw_dn=("raw_conviction", "dollar_neutral", 25),
            daily_dn=("daily_normalized", "dollar_neutral", 25),
            blend10_dn=("blended_vol_buffered", "dollar_neutral", 10),
            blend25_dn=("blended_vol_buffered", "dollar_neutral", 25),
            daily_ratio=("daily_normalized", "vol_ratio", 25),
            blend10_ratio=("blended_vol_buffered", "vol_ratio", 10),
            blend25_ratio=("blended_vol_buffered", "vol_ratio", 25))
        self.loo = {}
        for cap in (2, 3):
            for pct in TARGETS:
                target = pct/100
                suffix = f"_{pct}_{cap}x"
                keys = self.sweeps[suffix] = []
                for name, params in self.architectures.items():
                    if (pct, cap) != (15, 2) and name not in ("daily_dn", "blend10_dn", "blend10_ratio"):
                        continue
                    key = "pairs_"+name+suffix
                    keys.append(key)
                    track = name=="blend10_ratio" and cap==2 and pct in (10, 15)
                    w = self.pair(*params, pct, cap)
                    self.evaluate(key, w, target, cap, curve=cap==2 and pct in (10,15) and name in ("daily_dn","blend10_dn","blend10_ratio"),
                                  shadow=f"isolated_pairs_{pct}pct" if track else None)
                    if name=="blend10_ratio":
                        ratio = w
                        if pct==10:
                            capped = w
                    if cap==2 and pct in (10, 15) and name in ("daily_dn", "blend10_ratio"):
                        self.loo[key] = [key]
                        for omit in PAIRS:
                            ex = key+"_ex_"+omit
                            self.evaluate(ex, self.pair(*params, pct, cap, omit), target, cap)
                            self.loo[key].append(ex)
                for k in ("two", "three"):
                    key = "v3_"+k+suffix
                    keys.append(key)
                    self.evaluate(key, self.book([self.anchors[k]], target=target, cap=cap), target, cap)
                    key = "v4_selected_"+k+suffix
                    keys.append(key)
                    legs = list(self.selected)
                    if k=="three":
                        legs.append(self.unit(ratio))
                    headline = pct==15 and cap==2
                    self.evaluate(key, self.book(legs, .10, target, cap), target, cap, curve=headline,
                                  shadow=f"v4_{k}_sleeve_15pct" if headline else None)
                if cap==2:
                    # Limit both relative budget and pre-netting allocated pair risk.
                    u = self.unit(capped)
                    base = sum(self.selected)
                    budget = .10/target
                    # For z = base + b*u require target*b <= .10*risk(z).
                    b = np.full(len(u), budget)
                    for _ in range(24):
                        b = np.minimum(b, budget*self.m.risk(base+b[:, None]*u))
                    for name, legs in (("v4_three_sleeve_capped_pairs10", [base, b[:, None]*u]),
                                       ("carver_strict_two", self.strict)):
                        keys.append(name+suffix)
                        self.evaluate(name+suffix, self.book(legs, .10, target, cap), target, cap)
                log("sweep", suffix)


    def bootstrap(self):
        # Same paired stationary draws as Stage 1, compressed to date counts for all books.
        rng = np.random.default_rng(42)
        n = 1815
        counts = np.empty((4000, n))
        days = np.arange(n)
        for i in range(0, 4000, 100):
            restart = rng.random((100, n)) < .05
            start = np.maximum.accumulate(np.where(restart, days, 0), axis=1)
            offsets = rng.integers(n, size=start.shape)
            ids = (days + np.take_along_axis(offsets, start, axis=1)) % n
            counts[i:i+100] = [np.bincount(row, minlength=n) for row in ids]
        ci = {}
        for k in ("xs", "ts", "two", "three"):
            keys = [tag+"_"+k for tag in self.steps]
            for label in self.daily[keys[0]]:
                a = np.column_stack([self.daily[key][label].net_return.loc[slice(*WINDOWS["full"])] for key in keys])
                means = counts@a/n
                sr = means*np.sqrt(365)/np.sqrt((counts@(a*a)-n*means**2)/(n-1))
                limits = np.percentile(sr-sr[:, :1], [2.5, 97.5], axis=0)
                for j, key in enumerate(keys):
                    delta = self.results[key][label]["full"]["sharpe"]-self.results[keys[0]][label]["full"]["sharpe"]
                    ci.setdefault(key, {})[label] = dict(delta=delta, low=limits[0,j], high=limits[1,j])
        return ci

    def lock(self):
        inputs = {**self.m.hashes, **{str(f.relative_to(p.ROOT.parent)): p.digest(f)
                  for f in (PIT/"pit_manifest.json", PIT/"pit_quote_volume.parquet", ARCH/"weights.npz", ARCH/"daily_state.parquet")}}
        common = dict(cutoff=p.CUTOFF, inputs=inputs, execution_lag=1, reference_lag=0,
                      source={f.name:p.digest(f) for f in (Path(__file__), Path(v.__file__), Path(p.__file__),
                              Path(v.__file__).with_name("pairs.py"), Path(v.__file__).with_name("portfolio.py"))},
                      gross_cap=2, fee="PIT taker", screen_bps=5, screen_max_sr=.13, screen="quarterly one way",
                      slippage_bps=[5, [2,5,12]], adv_days=30, buffer=.10, vol_deadband=.10,
                      xs_net_deadband=.05, prior_cov_span=30, diagonal_shrinkage=.25,
                      vol="70% span 32, 15% expanding own, 15% PIT median", cross_family_rho=.5,
                      ewmac=list(v.EWMAC_SCALARS.items()), breakout=list(v.BREAKOUT_SCALARS.items()),
                      s19=list(v.XS_SCALARS.items())[1:], pairs=PAIRS, pair_params=self.architectures["blend10_ratio"],
                      pair_forecast="divergent_blend", pair_risk_cap=.35,
                      selected=dict(xs=self.selection["xs"], ts=self.selection["ts"]),
                      strict="six speeds, six breakouts and S19 DN", allocation="equal standalone EW risk before final buffer",
                      target_index="Open 2026-12-21 from close 2026-12-20. Lag 1 scheduled for 2026-12-22.")
        locked = {}
        with sqlite3.connect(OUT/"prospective_shadow.sqlite") as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("CREATE TABLE IF NOT EXISTS spec_registry(spec_hash TEXT PRIMARY KEY, candidate TEXT, cutoff TEXT, spec_json TEXT, UNIQUE(candidate,cutoff))")
            db.execute("CREATE TABLE IF NOT EXISTS daily_targets(spec_hash TEXT REFERENCES spec_registry, cutoff TEXT, symbol TEXT, target_weight REAL NOT NULL, PRIMARY KEY(spec_hash,cutoff,symbol))")
            db.execute("CREATE TABLE IF NOT EXISTS realized_shadow_log(spec_hash TEXT REFERENCES spec_registry, day TEXT, net_return REAL NOT NULL, PRIMARY KEY(spec_hash,day))")
            for table in ("spec_registry", "daily_targets", "realized_shadow_log"):
                for op in ("UPDATE", "DELETE"):
                    db.execute(f"""CREATE TRIGGER IF NOT EXISTS no_{op}_{table} BEFORE {op} ON {table}
                                  BEGIN SELECT RAISE(ABORT,'append only'); END""")
            for name, (key, row) in self.shadow.items():
                spec = dict(common, candidate=name, book=key, target=self.results[key]["target"],
                            target_hash=digest(row.to_dict()))
                h = digest(spec)
                locked[name] = dict(spec_hash=h, spec=spec)
                db.execute("INSERT OR IGNORE INTO spec_registry VALUES (?,?,?,?)", (h, name, p.CUTOFF, encode(spec)))
                assert db.execute("SELECT spec_json FROM spec_registry WHERE spec_hash=?", (h,)).fetchone() == (encode(spec),)
                db.executemany("INSERT OR IGNORE INTO daily_targets VALUES (?,?,?,?)",
                               [(h,p.CUTOFF,s,float(x)) for s,x in row.items()])
                stored = dict(db.execute("SELECT symbol,target_weight FROM daily_targets WHERE spec_hash=? AND cutoff=?", (h,p.CUTOFF)))
                assert stored == row.to_dict()
            assert len(locked)==5 and db.execute("PRAGMA integrity_check").fetchone()==("ok",)
        (OUT/"locked_v4_spec.json").write_text(json.dumps(locked, indent=2, allow_nan=False))
        return {k:x["spec_hash"] for k,x in locked.items()}

    def export(self):
        frames = []
        for key, labels in self.daily.items():
            for label, d in labels.items():
                f = d.loc["2020":"2026-12-20"].copy()
                equity = (1+f.net_return).groupby(f.index.year>=2022).cumprod()
                f["equity"] = equity
                f["drawdown"] = equity/equity.groupby(f.index.year>=2022).cummax().clip(lower=1)-1
                frames.append(f.assign(book=key, scenario=label))
        d = pd.concat(frames).rename_axis("date").reset_index()
        d.to_parquet(OUT/"daily_diagnostics.parquet", index=False, compression="zstd")
        d.pivot(index="date", columns=["book","scenario"], values="net_return").to_parquet(
            OUT/"daily_returns.parquet", compression="zstd")


def tables(data):
    books = data["books"]
    def sr(k, label=PRIMARY):
        return books[k][label]["full"]["sharpe"]
    sel = data["selection"]
    lines = ["# Carver v4 study", "", "## Key Findings & Surprises", "",
             f"- Largest daily parity error was {max(data['parity'].values()):.4g}.",
             f"- Selected {sel['xs']} and {sel['ts']}. {sel['rule']}",
             "- The five pairs were chosen with hindsight. All three-sleeve results inherit that bias.",
             "- The archive splits September on 20/21. Both that split and the requested 14/15 split appear below.",
             "- T+2 is primary. T+1 is the same-midnight reference. Flat5 charges 5 bps per side plus PIT taker fees.",
             "- Full-window net Sharpe from `books.<book>.<scenario>.full.sharpe` follows."]
    for key in ("v3_two","v3_three","v4_selected_two_15_2x","v4_selected_three_15_2x",
                "carver_strict_two","pairs_blend10_ratio_10_2x","pairs_blend10_ratio_15_2x"):
        lines.append(f"- {key} earned {sr(key):.4f} at T+2 and {sr(key,'t1_flat5'):.4f} at T+1.")
    lines += ["", *data["notes"]]
    def fmt(x):
        return "n/a" if x is None else f"{x:.6g}" if isinstance(x,float) else str(x)
    def table(title, path, headers, rows):
        lines.extend(["", "### "+title, "", f"Source `{path}`", "", "| "+" | ".join(headers)+" |",
                      "|"+"---|"*len(headers)])
        lines.extend("| "+" | ".join(map(fmt,row))+" |" for row in rows)
    table("Archived daily replay", "parity.<strategy>", ["Strategy","Maximum error"], data["parity"].items())
    table("Mean absolute forecasts", "forecasts.<model>.<family>", ["Model","EWMAC","Breakout","Combined"],
          ((k, x.get("ewmac"), x.get("breakout"), x["combined"]) for k,x in data["forecasts"].items()))
    table("Design selection", "selection.checks.<model>", ["Model","Sharpe gain","Turnover ratio","Eligible"],
          ((k,x["design_delta"],x["turnover_ratio"],x["eligible"]) for k,x in sel["checks"].items()))
    lines += ["", f"Nominee {sel['nominee'] or 'none'}. Confirmation gain {fmt(sel['confirmation_delta'])}."]
    fields = list(books["v3_two"][PRIMARY]["full"])
    for scenario in ("t2_flat5","t1_flat5","t2_tiered","t1_tiered"):
        table("Waterfall against v3, "+scenario, f"bootstrap.<book>.{scenario}",
              ["Book","Delta","Low","High"], ((k,*[x[scenario][f] for f in ("delta","low","high")])
              for k,x in data["bootstrap"].items()))
        for window in WINDOWS:
            table(scenario+" / "+window, f"books.<book>.{scenario}.{window}.<column>", ["Book",*fields],
                  ((k,*[x[scenario][window][f] for f in fields]) for k,x in books.items()))
    table("Slippage sensitivity at T+2", "cost_curve.<book>.<bps>.<column>", ["Book","bps",*fields],
          ((k,b,*[r[f] for f in fields]) for k,x in data["cost_curve"].items() for b,r in x.items()))
    table("Locked prospective candidates", "shadow.<candidate>", ["Candidate","SHA-256"], data["shadow"].items())
    (REPORT/"v4_tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    before = snapshot()
    s = Study()
    s.anchor()
    s.candidates()
    ci = s.bootstrap()
    s.sweep()
    s.export()
    assert snapshot()==before, "Archived file or directory metadata changed"
    data = dict(windows=WINDOWS, market=s.m.meta, input_contracts=687, parity=s.parity, selection=s.selection,
                forecasts=s.forecasts, bootstrap=ci, pair_architectures=s.architectures, leave_one_out=s.loo,
                sweep=s.sweeps, cost_curve=s.curves, books=s.results, archive_entries_checked=len(before),
                notes=[
                "Rates and drawdowns are decimal fractions. pct_at_cap uses percent. Drags and signed funding are annual arithmetic amounts. Vol error is realized minus target. RMSE uses trailing 60-day sample volatility including prior history. Undefined values are null.",
                "Exploratory 2020–21 includes warm-up cash days. Mean 2020 PIT breadth was 14.38 and the longest breakout needs 320 closes.",
                "Both fills use fixed quarterly 5 bps one-way screens plus taker fees. Tiered execution uses prior 30-day quote ADV with 2/5/12 bps tiers at $500m/$50m. BTC uses the dense benchmark price column without perpetual settlements.",
                "The legacy reconstruction retains the v3 25% inner controls and excludes 2/8 from rank XS. The FDM step pools TS families before the inner control. Rank XS keeps separate ranks. Final bands use mean absolute active weight, a 10% multiplier deadband and a 5% net deadband on standalone DN XS.",
                "Strict uses the six-speed hierarchical forecast and S19 DN with equal standalone risk. Waterfall and strict use the archived isolated pair direction. Selected three uses blended 10% buffer vol-ratio pairs, chosen as a fixed Strategy 28 diagnostic independently of XS/TS selection.",
                "Sweep suffix is target percent then gross cap. V3 rescales archived directions. Capped pairs use a 10% sleeve and relative budget 10/target limited to 10% allocated forecast risk before the common final buffer. Gross limits apply to net books.",
                "All bootstrap intervals use 4,000 paired stationary draws, 20-day mean block and seed 42. Confirmation is a single veto, not an untouched prospective return. Equity and drawdown reset on 2022-01-01.",
                "Shadow rows are open-indexed cutoff targets for the next delayed fill. The realized ledger starts empty. No prospective performance is inferred."])
    encode(data)
    data["shadow"] = s.lock()
    data["runtime_seconds"] = time.monotonic()-START
    path = REPORT/"v4_verified_metrics.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    verified = json.loads(path.read_text(encoding="utf-8"))
    assert encode(verified)==encode(data)
    tables(verified)
    log("complete", len(s.results), "books")


if __name__ == "__main__":
    main()
