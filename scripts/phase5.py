"""Shared next-open accounting, point-in-time inputs and selection for Phase 5."""
from pathlib import Path
import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd

from momo_bot.research.config import CARVER_BREAKOUT_SCALARS, EWMAC_RULES
from momo_bot.research.pairs import _btc_regression
from momo_bot.research.study_metrics import REGIMES, deflated_sharpe
from momo_bot.strategies.scalars import CARVER_EWMAC_FORECAST_SCALARS
from scripts.execute_carver_breakout_v2 import breakout_components, eligibility_path
from scripts.execute_complete_crypto_study import components, refit_indices, capped_simplex, pooled_pnl_scores
from scripts.execute_full_crypto_study import funding_coefficients

ROOT = Path(__file__).resolve().parents[1] / "data_store/crypto_momentum_research"
PIT, STATIC = "pit_universe_10m", "repaired_static"
CUTOFF = "2026-12-21"
BPS = (5, 10, 15, 25)
BUFFER = "carver_buffer_25pct"
# Monthly membership folders. The second is the gold-free mask behind the v2 baseline.
GOLD, NO_GOLD = "inputs_pit_v2", "inputs_pit_v2/membership_no_gold"
# Study folders. _v2 is gold-free, _v2_paxg admits PAXG, and _v3 also corrects the breakout cost filter.
XS_DIR, TS_DIR = "cross_sectional_trend_v3", "production_like_walkforward_v3"
PAIRS_DIR, MULTI_DIR = "pairs_momentum_v1", "multi_sleeve_v3"
CONTROLS = ("daily_unbuffered", "target_ema_5d", BUFFER)
# Round trips of the average position a year for breakout 10/20/40/80/160, each horizon traded alone.
# Measured in each study's own books on 2020-21, before the first test day. validate_phase5.py repeats it.
# Carver's published table (107, 50, 25, 12 and 6) switched off fast rules that these books can afford.
BREAKOUT_TURNOVER = {
    "ts": dict(zip(CONTROLS, ((79.1, 38.1, 22.0, 15.6, 12.5), (47.7, 28.1, 18.9, 14.4, 11.9),
                              (48.2, 22.0, 12.0, 7.3, 4.9)))),
    "xs": dict(zip(CONTROLS, ((90.5, 47.4, 29.2, 20.5, 16.9), (54.3, 31.3, 21.1, 15.7, 13.2),
                              (68.4, 32.0, 18.1, 11.1, 8.3)))),
}
EXTRA = ["ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "ZECUSDT", "BTCUSDT"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(out, name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(out / (name + ".csv"), index=False)
    df.to_parquet(out / (name + ".parquet"), index=False)


def lag(x):
    return np.concatenate([np.zeros_like(x[:1]), x[:-1]])


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


class Market:
    """Store one compact set of current and prior symbols per date, including exits."""

    def __init__(self, universe, pairs=False, masks=(GOLD,)):
        pit = universe == PIT
        d = ROOT / ("inputs_pit_v2" if pit else "inputs")
        lineage = [ROOT / folder / "pit_universe_10m.parquet" for folder in masks]
        members = pd.read_parquet(lineage[0])
        for path in lineage[1:]:
            members |= pd.read_parquet(path)
        if pit:
            names = list(members.columns[members.any()])
        else:
            lineage.append(ROOT / masks[0] / "pit_manifest.json")
            manifest = json.loads(lineage[-1].read_text())
            excluded = manifest["membership"]["excluded_bases"]
            names = [s for s in manifest["static_members"] if s[:-4] not in excluded]
        names = sorted(set(names) | (set(EXTRA) if pairs else set()))
        cp = d / "pit_close_prices.parquet" if pit else ROOT.parent / "crypto_research_prices_1d.pkl"
        op = d / ("pit_open_prices.parquet" if pit else "portfolio_open_prices.parquet")
        fp = d / ("pit_funding_events.parquet" if pit else "funding_events.parquet")
        fee = d / ("pit_commission_rates.csv" if pit else "commission_rates.csv")
        self.hashes = {str(p.relative_to(ROOT.parent)): digest(p) for p in (cp, op, fp, fee, *lineage)}
        c = pd.read_parquet(cp, columns=names) if pit else pd.read_pickle(cp)[names]
        o = pd.read_parquet(op, columns=names)
        assert c.index.equals(pd.date_range("2019-09-08", CUTOFF)) and c.index.equals(o.index)
        self.c, self.o, self.index, self.names = c, o, c.index, names
        self.returns = c.pct_change(fill_method=None)
        self.commission = pd.read_csv(fee).set_index("symbol").loc[names]
        assert self.commission.taker.notna().all()
        self.universe = universe
        self.members = members[names] if pit else c.notna()
        if not pit and "PAXGUSDT" in c:
            # The snapshot list is hindsight. PAXG still waits for its point-in-time admission.
            self.members["PAXGUSDT"] &= members.PAXGUSDT
        active = self.members.copy()
        if pairs:
            active[EXTRA] = o[EXTRA].notna()
        available = (active | active.shift(fill_value=False)).to_numpy()
        self.ids = np.full((len(c), available.sum(1).max()), len(names), dtype=int)
        for row, valid in zip(self.ids, available):
            row[:valid.sum()] = np.flatnonzero(valid)
        self.rows = np.arange(len(c))[:, None]
        # Sentinel column is always zero, including on the first date.
        lookup = np.full((len(c), len(names)+1), self.ids.shape[1], dtype=int)
        lookup[self.rows, self.ids] = np.arange(self.ids.shape[1])
        lookup[:, -1] = self.ids.shape[1]
        self.prev = np.vstack([np.full_like(self.ids[:1], self.ids.shape[1]),
                               lookup[self.rows[:-1], self.ids[1:]]])
        self.live = self.pack(self.members & o.notna())
        self.fees = np.r_[self.commission.taker.to_numpy(), 0][self.ids]
        terminal = o.notna() & o.shift(-1).isna() & c.notna()
        terminal.iloc[-1] = False
        forward = o.shift(-1).mask(terminal, c) / o - 1
        self.forward = forward
        self.r = self.pack(forward.fillna(0))
        self.terminal = self.pack(terminal)
        self.btc = forward.BTCUSDT.to_numpy()
        events = pd.read_parquet(fp)
        events = events.loc[events.mark_price_source.ne("prelisting_first_mark_not_tradable")]
        same, midnight = [], []
        for i in range(0, len(names), 65):
            group = names[i:i+65]
            sample = events.loc[events.symbol.isin(group)]
            a, b = funding_coefficients(c[group], sample, open_prices=o[group])
            same.append(a)
            midnight.append(b)
        self.same_full, self.mid_full = pd.concat(same, axis=1), pd.concat(midnight, axis=1)
        self.same, self.mid = self.pack(self.same_full), self.pack(self.mid_full)
        del events
        self.covariance = self._covariance()
        self.meta = dict(input_hashes=self.hashes, symbols=len(names), max_members=int(self.members.sum(1).max()),
                         cutoff_members=int(self.members.iloc[-1].sum()), terminal_member_bars=int((self.members & terminal).sum().sum()))

    def pack(self, x):
        return np.pad(np.asarray(x), ((0, 0), (0, 1)))[self.rows, self.ids]

    def previous(self, w):
        return np.pad(w, ((1, 0), (0, 1)))[self.rows, self.prev]

    def _covariance(self):
        # Same missing-data recursion as ex_ante_portfolio_vol. Store only today's submatrix.
        a = 2 / 31
        n = len(self.names)
        mean = np.full(n, np.nan)
        cov = np.zeros((n+1, n+1))
        matrices = np.empty((*self.ids.shape, self.ids.shape[1]))
        for t, (r, ids) in enumerate(zip(self.returns.to_numpy(), self.ids)):
            v = cov[np.ix_(ids, ids)] * 365
            matrices[t] = 0.75 * v + 0.25 * np.diag(v.diagonal())
            obs = np.isfinite(r)
            fresh = obs & np.isnan(mean)
            mean[fresh] = r[fresh]
            delta = np.where(obs, r - mean, 0)
            mean += a * delta
            decay = np.where(obs, np.sqrt(1 - a), 1.)
            cov[:-1, :-1] *= np.outer(decay, decay)
            cov[:-1, :-1] += a * (1 - a) * np.outer(delta, delta)
        return matrices

    def load(self, path, key):
        """Bring a saved book onto this market's slots, matched by symbol."""
        with np.load(path) as saved:
            assert np.array_equal(saved["dates"], self.index.to_numpy())
            dense = np.zeros((len(self.index), len(saved["symbols"])+1))
            dense[self.rows, saved["ids"]] = saved[key]
            panel = pd.DataFrame(dense[:, :-1], columns=saved["symbols"])
        w = self.pack(panel.reindex(columns=self.names, fill_value=0))
        assert np.isclose(abs(w).sum(), abs(dense).sum()), (key, "position outside this market's membership")
        return w

    def risk(self, w):
        return np.sqrt(np.maximum(np.einsum("ti,tij,tj->t", w, self.covariance, w), 0))

    def scale(self, w, conviction=False):
        vol = self.risk(w)
        denom = np.maximum(vol, 1 if conviction else 1e-12)
        return np.minimum(.15 / denom, 2 / np.maximum(abs(w).sum(1), 1e-12))[:, None]

    def normalize(self, w):
        return w * self.scale(w)

    def control(self, raw, valid, control, exposure=None, normal=None, allow_short=None):
        """Project before sizing and after trading. No cash re-leveraging for TS."""
        def project(x):
            if exposure is None:
                return x
            return x - exposure * (dot(x, exposure) / np.maximum(dot(exposure, exposure), 1e-16))[:, None]

        raw = project(np.where(valid, raw, 0))
        scale = self.scale(raw, conviction=normal is not None)
        target = raw * scale
        if control == "daily_unbuffered":
            return target
        if normal is None:
            size = abs(target).sum(1) / valid.sum(1).clip(min=1)
            width = .25 * size[:, None]
        else:
            width = .25 * scale * normal
        w = np.zeros_like(target)
        prev = np.zeros(target.shape[1]+1)
        norm = dot(exposure, exposure) if exposure is not None else None
        for t in range(1, len(target)):
            if control == BUFFER:
                growth = 1 + w[t-1] @ self.r[t-1]
                prev[:-1] = w[t-1] * (1 + self.r[t-1]) * ~self.terminal[t-1] / growth
                row = np.clip(prev[self.prev[t]], target[t] - width[t], target[t] + width[t])
            else:
                prev[:-1] = w[t-1]
                row = (2 * prev[self.prev[t]] + target[t]) / 3
            row[~valid[t]] = 0
            if allow_short is not None and not allow_short[t]:
                np.maximum(row, 0, out=row)
            if exposure is not None and norm[t] > 0:
                row -= exposure[t] * ((row @ exposure[t]) / norm[t])
            w[t] = row * (2 / max(2, abs(row).sum()))
        return w

    def trades(self, w, gross):
        prior = self.previous(w * (1 + self.r) * ~self.terminal)
        drift = prior / (1 + lag(gross))[:, None]
        exits = abs(w) * (1 + self.r) * self.terminal
        return abs(w - drift) + exits, exits.sum(1)

    def account(self, w):
        assert np.isfinite(w).all() and abs(w).sum(1).max() <= 2 + 1e-10
        gross = dot(w, self.r)
        assert gross.min() > -1
        trades, terminal = self.trades(w, gross)
        fees = dot(trades, self.fees)
        turnover = trades.sum(1)
        funding = dot(w, self.same) + dot(self.previous(w * ~self.terminal), self.mid)
        gross[-1] = np.nan
        return pd.DataFrame(dict(gross_return=gross, fees=fees, slippage=turnover*.0005,
                                 funding_return=funding, net_return=gross-fees-turnover*.0005+funding,
                                 turnover=turnover, terminal_turnover=terminal, net_exposure=w.sum(1),
                                 gross_exposure=abs(w).sum(1), active_symbols=(abs(w)>1e-14).sum(1),
                                 ex_ante_vol=self.risk(w), btc_return=self.btc), index=self.index)

    def attribute(self, w):
        """The per-ticker terms that account() sums. Same fills, costs and equity base."""
        gross = w * self.r
        trades, _ = self.trades(w, gross.sum(1))
        d = dict(gross_return=gross, fees=trades * self.fees, slippage=trades * .0005,
                 funding_return=w * self.same + self.previous(w * ~self.terminal) * self.mid, turnover=trades)
        gross[-1] = np.nan
        d["net_return"] = gross - d["fees"] - d["slippage"] + d["funding_return"]
        return d


def breakouts(m):
    """Every horizon at its fixed Carver scale, before the cost filter."""
    x = breakout_components(m.c)
    x *= [s for _, s in CARVER_BREAKOUT_SCALARS]
    for j, (h, _) in enumerate(CARVER_BREAKOUT_SCALARS):
        x[:, :, j][m.c.rolling(h, min_periods=h).mean().isna().to_numpy()] = np.nan
    return x.clip(-20, 20)


def signals(m, window, family, study):
    """Rule forecasts for each turnover control in the "ts" or "xs" study.

    Breakout drops a horizon while its trading costs exceed the budget. The quarterly check uses the
    last completed close and how often that book trades. EWMAC is the same for every control."""
    if family == "ts":
        x = components(m.c, window)
        x *= [CARVER_EWMAC_FORECAST_SCALARS[r] for r in EWMAC_RULES]
        return dict.fromkeys(CONTROLS, x.clip(-20, 20))
    raw, x = breakouts(m), {}
    for control, turnover in BREAKOUT_TURNOVER[study].items():
        eligible, _ = eligibility_path(m.c, m.commission.maker, m.commission.taker, taker_share=1, slippage_bps=5,
                                       risk_window=window, schedule="quarterly", turnover=turnover,
                                       turnover_basis="round_trip")
        x[control] = np.where(eligible, raw, np.nan)
    return x


def per_control(x, combine):
    """Combine the rules for each control, once if they all share the same forecasts."""
    if all(v is x[BUFFER] for v in x.values()):
        return dict.fromkeys(x, combine(x[BUFFER]))
    return {control: combine(v) for control, v in x.items()}


def average(x, weights=None):
    if weights is None:
        weights = 1.
    den = (np.isfinite(x) * weights).sum(2)
    return np.divide(np.nansum(x * weights, 2), den, out=np.full_like(den, np.nan), where=den > 0)


def shrunk(m, x, vol):
    """Quarterly, 730-day pooled rule refits with 80% weight on equal."""
    units = np.divide(x / 10, vol[:, :, None], out=np.full_like(x, np.nan), where=vol[:, :, None] > 0)
    units[~m.members.to_numpy()] = np.nan
    w = np.full((len(x), 5), .2)
    ret = m.forward.to_numpy()
    for t in refit_indices(m.index, "quarterly"):
        start = max(t - 730, 0)
        # Last label ends at the open immediately before the refit.
        pos = units[start:t-2]
        cost = np.abs(np.diff(np.nan_to_num(pos), axis=0, prepend=np.zeros_like(pos[:1]))) * .001
        pnl = pos * ret[start+1:t-1, :, None] - cost
        score = pooled_pnl_scores(pnl, t - start)
        if score.sum() > 0:
            w[t+1:] = capped_simplex(.16 + .2 * score / score.sum(), .25)
        else:
            w[t+1:] = .2
    return average(x, w[:, None, :])


def metrics(d, trials, bps=5):
    f = d.loc[d.gross_return.notna()]
    net = (f.gross_return + f.funding_return - f.fees - f.turnover * (bps / 1e4)).to_numpy()
    eq = (1 + net).cumprod()
    ann, vol = net.mean()*365, net.std(ddof=1)*np.sqrt(365)
    beta, corr, alpha, t = _btc_regression(net, f.btc_return.to_numpy())
    return dict(days=len(f), annual_return=ann, annual_volatility=vol, net_sharpe=ann/vol if vol else np.nan,
                cumulative_return=eq[-1]-1, cagr=eq[-1]**(365/len(f))-1,
                max_drawdown=(eq/np.maximum.accumulate(eq.clip(min=1))-1).min(),
                annual_turnover=f.turnover.mean()*365, funding_return=f.funding_return.sum(),
                fees_return=f.fees.sum(), slippage_return=f.turnover.sum()*bps/1e4,
                btc_beta=beta, btc_corr=corr, btc_alpha_ann=alpha, btc_alpha_tstat=t,
                max_abs_net_exposure=f.net_exposure.abs().max(), **deflated_sharpe(net, trials))


def windows(d):
    for name, dates in REGIMES.items():
        yield name, d.loc[slice(*dates)]


def full(d):
    return d.loc["2022-01-01":"2026-12-20"]


def write_manifest(out, metadata):
    metadata.update(cutoff=CUTOFF, regimes=REGIMES, slippage_bps=BPS, target_vol=.15, gross_cap=2,
                    covariance={"span": 30, "shrinkage": .25}, activation="next_open",
                    funding="minute-rounded, midnight prior opening notional, otherwise same opening notional",
                    terminal="last close / open, exit at close, no cutoff realization",
                    dsr_null="annual Gaussian zero-SR null maximum, adjusted observed skew and kurtosis")
    (out / "study_manifest.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf8")


class Study:
    def __init__(self, directory, trials, xs):
        self.out = ROOT / directory
        self.out.mkdir(exist_ok=True)
        self.trials, self.xs = trials, xs
        self.summary, self.regimes, self.stress, self.daily = [], [], [], []
        self.fold, self.stitched, self.ledger, self.ablation = [], [], [], []
        self.meta = dict(universes={}, trials_per_universe=trials, selection_uses_holdout_metrics=False,
                         selection="rolling_730d, 1-day purge, best feasible triple with pairwise corr < 0.90. "
                                   "Score = train SR - 0.25 * half-period SR gap - 0.002 * annual turnover",
                         cost_filter="quarterly, twice one-way cost, round trips measured on 2020-21, SR budget 0.15",
                         breakout_turnover=BREAKOUT_TURNOVER["xs" if xs else "ts"],
                         outer_folds=[], production_signals_changed=False)

    def start(self, m):
        self.m = m
        self.meta["universes"][m.universe] = m.meta
        self.candidates, self.weights, self.states = [], {}, {}

    def add(self, name, w, candidate=True, report=True, extra=None, **labels):
        m = self.m
        d = m.account(w)
        if extra:
            for k, v in extra.items():
                d[k] = v
        if candidate:
            self.candidates.append(name)
        if candidate or report:
            self.weights[name], self.states[name] = w, d
        base = dict(universe=m.universe, strategy=name, **labels)
        if report:
            self.summary.append(dict(**base, **metrics(full(d), self.trials)))
            self.daily.append(d.assign(**base))
            self.regimes.extend(dict(**base, regime=k, **metrics(f, self.trials)) for k, f in windows(d))
            self.stress.extend(dict(**base, slippage_bps=b, **metrics(full(d), self.trials, b)) for b in BPS)
        return d

    def stitch(self, baseline):
        m, names = self.m, self.candidates
        assert len(names) == self.trials == len(set(names))
        pnl = pd.DataFrame({n: self.states[n].net_return for n in names})
        to = pd.DataFrame({n: self.states[n].turnover for n in names})
        books = {key: np.zeros_like(self.weights[baseline]) for key in ("regularized_top3", "raw_argmax")}
        max_corr = []
        for year in range(2022, 2027):
            start = pd.Timestamp(year, 1, 1)
            end = start - pd.Timedelta(days=2)
            train = pnl.loc[:end].tail(730)
            assert len(train) == 730
            test = m.index.year == year
            if m.universe == PIT:
                self.meta["outer_folds"].append(dict(fold=year, train_start=str(train.index[0].date()),
                                                     cutoff=str(end.date()), test_start=str(start.date()),
                                                     test_end=str(min(m.index[test][-1], m.index[-2]).date())))

            def sr(x):
                return x.mean() * np.sqrt(365) / x.std()

            raw = sr(train)
            arg = raw.idxmax()
            score = raw - .25 * (sr(train.iloc[:365])-sr(train.iloc[365:])).abs() - .002 * 365 * to.loc[train.index].mean()
            corr, scores = train.corr().to_numpy(), score.to_numpy()
            assert np.isfinite(scores).all() and np.isfinite(corr).all()
            ok = corr < .90
            triples = ((i, j, k) for i, j, k in combinations(range(len(names)), 3)
                       if ok[i, j] and ok[i, k] and ok[j, k])
            slots = max(triples, key=lambda ijk: sum(scores[i] for i in ijk))
            selected = [names[i] for i in sorted(slots, key=lambda i: -scores[i])]
            max_corr.append(float(max(corr[i, j] for i, j in combinations(slots, 2))))
            print(m.universe, year, selected, max_corr[-1], flush=True)
            for name in names:
                self.ledger.append(dict(variant=m.universe, fold=year, model=name, train_sharpe=raw[name],
                                        score=score[name], selected=name in selected, argmax=name == arg,
                                        rank=selected.index(name)+1 if name in selected else 0,
                                        max_pairwise_slot_correlation=max_corr[-1]))
            books["raw_argmax"][test] = self.weights[arg][test]
            books["regularized_top3"][test] = sum(self.weights[n][test] for n in selected) / 3
        m.meta["max_pairwise_slot_correlation"] = max(max_corr)
        books["fixed_zero_opt"] = self.weights[baseline].copy()
        for name, book in books.items():
            # Compare all three at the same combined volatility. Account for switches at fold boundaries.
            book[m.index.year < 2022] = 0
            w = m.normalize(book)
            d = self.add(name, w, candidate=False, report=False)
            self.weights[name] = w
            d = d.loc["2022":]
            labels = dict(universe=m.universe, strategy=name)
            self.daily.append(d.assign(**labels))
            self.stitched.append(dict(**labels, **metrics(full(d), self.trials)))
            self.fold.extend(dict(**labels, fold=year, **metrics(f, self.trials)) for year, f in d.groupby(d.index.year))
            self.regimes.extend(dict(**labels, regime=k, **metrics(f, self.trials)) for k, f in windows(d))
            self.stress.extend(dict(**labels, slippage_bps=b, **metrics(full(d), self.trials, b)) for b in BPS)
        m.meta["fixed_baseline"] = baseline
        active = pd.concat([full(d).active_symbols for d in self.states.values()])
        m.meta["min_active_symbols"] = int(active[active > 0].min())
        m.meta["cash_only_book_days"] = int((active == 0).sum())
        m.meta["funding_non_zero_pre_2023_10_31"] = all(
            d.loc["2022":"2023-10-30", "funding_return"].abs().sum() > 0 for d in self.states.values())
        np.savez_compressed(self.out / (m.universe + "_weights.npz"), symbols=np.asarray(m.names),
                            ids=m.ids, dates=m.index.to_numpy(), **self.weights)
        self.weights.clear()
        self.m = None

    def finish(self):
        save(self.out, "summary", self.summary)
        save(self.out, "outer_fold_metrics", self.fold)
        save(self.out, "rolling_stitched_metrics" if self.xs else "stitched_oos_metrics", self.stitched)
        for name, rows in (("regime_breakdown", self.regimes), ("slippage_sensitivity", self.stress),
                           ("asymmetric_and_carry_ablation", self.ablation), ("rolling_selection_ledger", self.ledger)):
            if rows:
                pd.DataFrame(rows).to_csv(self.out / (name+".csv"), index=False)
        daily = pd.concat(self.daily).rename_axis("timestamp").reset_index()
        daily["variant"] = daily.universe
        daily["fee"], daily["funding"] = daily.fees, daily.funding_return
        daily.to_parquet(self.out / ("daily_state.parquet" if self.xs else "daily_portfolio_state.parquet"),
                         index=False, compression="zstd")
        for field, op in [("min_active_symbols", min), ("max_pairwise_slot_correlation", max),
                          ("funding_non_zero_pre_2023_10_31", all)]:
            self.meta[field] = op(x[field] for x in self.meta["universes"].values())
        write_manifest(self.out, self.meta)
