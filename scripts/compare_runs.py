"""What one change did to every book, paired day by day against the runs before it.

python scripts/compare_runs.py paxg          admitting PAXG point in time (v2_paxg against gold-free v2)
python scripts/compare_runs.py cost_filter   measured breakout turnover in the cost filter (v3 against v2_paxg)

Both sides share prices, costs, funding and dates. Results go to the newer multi-sleeve folder.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import ConciseDateFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from momo_bot.research.study_metrics import REGIMES
from scripts.execute_multi_sleeve_v2 import PAIRS, TS, XS, combine
from scripts.phase5 import GOLD, NO_GOLD, PAIRS_DIR, PIT, ROOT, Market, digest, metrics

STATE = {"cross_sectional_trend": "daily_state.parquet", "production_like_walkforward": "daily_portfolio_state.parquet",
         "multi_sleeve": "daily_state.parquet"}
XS_STUDY, TS_STUDY, MULTI = STATE
FULL, SEP, DEC = "full_2022_2026", "holdout_2026_sep", "prosp_oos_sep_dec"
THREE = "three_sleeve_xs_ts_sym_pairs"
EWMAC_OR_PAIRS = {XS_STUDY: ("xsm_", "fixed_zero_opt"), TS_STUDY: ("ts_", "fixed_zero_opt"), MULTI: "pairs_"}
CHANGES = {
    "paxg": dict(
        old="_v2", new="_v2_paxg", before="no_gold", after="paxg", placement="three_sleeve_gold_placement",
        windows={FULL: REGIMES[FULL], "since_paxg_2025_07": ("2025-07-01", "2026-12-20"), SEP: REGIMES[SEP],
                 DEC: REGIMES[DEC]},
        # Nothing may move before PAXG qualifies.
        untouched=lambda study, book: slice(None, "2025-06-30"),
        title="PAXG barely moves the 3-sleeve book", labels=("Without gold", "With PAXG"),
        panels=((THREE, FULL, "Full study"), (THREE, "since_paxg_2025_07", "Since PAXG joined")),
        mark=("2025-07-01", "PAXG joins\n1 Jul 2025")),
    "cost_filter": dict(
        old="_v2_paxg", new="_v3", before="old_filter", after="new_filter", placement="three_sleeve_filter_placement",
        windows={FULL: REGIMES[FULL], SEP: REGIMES[SEP], DEC: REGIMES[DEC],
                 **{str(y): (f"{y}-01-01", min(f"{y}-12-31", "2026-12-20")) for y in range(2022, 2027)}},
        # Only breakout has a cost filter.
        untouched=lambda study, book: slice(None) if book.startswith(EWMAC_OR_PAIRS[study]) else None,
        title="Correcting the breakout cost filter", labels=("Old filter", "Corrected filter"),
        panels=((THREE, FULL, "3-sleeve"), ("ts_sym_only", FULL, "TS/BO only")), mark=None),
}
BLOCK, DRAWS = 20, 4000
DRAW = {}


def annual_sharpe(x):
    return x.mean(-1) / x.std(-1, ddof=1) * np.sqrt(365)


def bootstrap_index(n):
    """Stationary bootstrap. One shared draw per window keeps every comparison paired."""
    rng = np.random.default_rng(3107)
    index = rng.integers(n, size=(DRAWS, n))
    restart = rng.random((DRAWS, n)) < 1 / BLOCK
    for t in range(1, n):
        index[:, t] = np.where(restart[:, t], index[:, t], (index[:, t-1] + 1) % n)
    return index


def compare(change, old, new, **labels):
    """old and new are daily frames on the same dates."""
    for window, (start, end) in change["windows"].items():
        a, b = (d.loc[start:end] for d in (old, new))
        assert a.index.equals(b.index) and a.net_return.notna().all() and b.net_return.notna().all()
        index = DRAW.setdefault(len(a), bootstrap_index(len(a)))
        x, y = a.net_return.to_numpy(), b.net_return.to_numpy()
        shift = annual_sharpe(y[index]) - annual_sharpe(x[index])
        before, after = metrics(a, 1), metrics(b, 1)
        row = dict(**labels, window=window, days=len(a), delta_sharpe=after["net_sharpe"] - before["net_sharpe"],
                   delta_ci_low=np.quantile(shift, .025), delta_ci_high=np.quantile(shift, .975),
                   sharpe_standard_error=after["sharpe_se"], daily_correlation=np.corrcoef(x, y)[0, 1])
        for field in ("net_sharpe", "cagr", "max_drawdown", "annual_volatility", "annual_turnover", "btc_beta"):
            row[f"{field}_{change['before']}"], row[f"{field}_{change['after']}"] = before[field], after[field]
        yield row


def daily(folder, name):
    d = pd.read_parquet(ROOT / folder / name, columns=None)
    d = d[d.universe.eq(PIT)] if "universe" in d else d[d.strategy.ne("btc_buy_hold")]
    return {k: x.set_index("timestamp") for k, x in d.groupby("strategy", sort=False)}


def role(m, book, w):
    """How big PAXG is in a book, and what it earned there."""
    slot = m.ids == m.names.index("PAXGUSDT")
    parts = m.attribute(w)
    live = m.members.PAXGUSDT.to_numpy() & (m.index < m.index[-1])
    risk = w * np.einsum("tij,tj->ti", m.covariance, w)
    held = (w * slot).sum(1)[live]
    net = np.where(slot, parts["net_return"], 0).sum(1)[live]
    return dict(book=book, days=int(live.sum()), mean_abs_weight=abs(held).mean(), max_abs_weight=abs(held).max(),
                share_long=(held > 0).mean(), share_of_gross=(abs(held) / abs(w[live]).sum(1)).mean(),
                share_of_risk=(risk * slot).sum(1)[live].sum() / risk[live].sum(),
                net_contribution=net.sum(), contribution_sharpe=annual_sharpe(net),
                book_net_return=np.nansum(parts["net_return"][live]))


def plot(change, old, new, path):
    """Growth of $1 before and after the change."""
    ink, soft = "#191919", "#666666"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": ink,
                         "xtick.color": soft, "ytick.color": soft, "axes.edgecolor": "#c2c2c2"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), width_ratios=(3, 2))
    for ax, (book, window, title) in zip(axes, change["panels"]):
        sharpe = []
        for runs, color, label in zip((old, new), ("#8a8a8a", "#257de0"), change["labels"]):
            net = runs[book].net_return.loc[slice(*change["windows"][window])]
            sharpe.append(annual_sharpe(net.to_numpy()))
            # A day's return is earned by the next open.
            ax.plot([net.index[0], *(net.index + pd.Timedelta(days=1))], [1, *(1 + net).cumprod()],
                    color=color, lw=1.6, label=label)
        ax.set_title(f"{title}: Sharpe {sharpe[0]:.3f} to {sharpe[1]:.3f}", loc="left", fontsize=10.5, color=ink)
        ax.yaxis.set_major_formatter("${x:.2f}")
        ax.xaxis.set_major_formatter(ConciseDateFormatter(ax.xaxis.get_major_locator()))
        ax.grid(axis="y", color="#e7e7e7", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    if change["mark"]:
        day, text = pd.Timestamp(change["mark"][0]), change["mark"][1]
        axes[0].axvline(day, color=soft, lw=1.1, ls=(0, (6, 4)))
        axes[0].annotate(text, (day, .03), xycoords=("data", "axes fraction"), xytext=(-6, 0),
                         textcoords="offset points", ha="right", color=soft, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right",
               bbox_to_anchor=(.985, .945))
    fig.text(.012, .925, change["title"], fontsize=14, fontweight="semibold")
    fig.text(.012, .87, "Growth of $1 after fees, slippage and funding", color=soft)
    fig.tight_layout(rect=(0, 0, 1, .86))
    fig.savefig(path, dpi=160)


def main(name):
    change = CHANGES[name]
    suffixes = change["old"], change["new"]
    multi = MULTI + change["new"]
    out, rows = ROOT / multi, []
    for study, file in STATE.items():
        old, new = (daily(study + suffix, file) for suffix in suffixes)
        assert list(old) == list(new)
        for book in new:
            same = change["untouched"](study, book)
            if same is not None:
                columns = ["gross_return", "net_return", "turnover", "gross_exposure"]
                pd.testing.assert_frame_equal(old[book].loc[same, columns], new[book].loc[same, columns],
                                              rtol=0, atol=1e-12)
            rows.extend(compare(change, old[book], new[book], study=study + change["new"], strategy=book))
        if study == MULTI:
            plot(change, old, new, out / f"{name}_impact.png")

    # One market that can hold either membership, so sleeves from both runs combine on equal terms.
    m = Market(PIT, pairs=True, masks=(GOLD, NO_GOLD))
    legs = pd.read_parquet(ROOT / PAIRS_DIR / "daily_leg_weights.parquet", filters=[("spec", "==", PAIRS[0])])
    pairs = m.pack(legs.pivot(index="timestamp", columns="symbol", values="weight").reindex(
        columns=m.names, fill_value=0))
    sleeve = {}
    for suffix in suffixes:
        for key, study, books in (("XS", XS_STUDY, XS), ("TS", TS_STUDY, TS)):
            path = ROOT / (study + suffix) / (PIT + "_weights.npz")
            sleeve[key, suffix] = sum(m.load(path, b) for b in books) / len(books)
    was, now = suffixes
    books = {}
    for where, xs, ts in ((change["before"], was, was), ("everywhere", now, now), ("ts_bo_only", was, now),
                          ("xs_only", now, was)):
        books[where], state = combine(m, {"XS": sleeve["XS", xs], "TS": sleeve["TS", ts], "Pairs": pairs},
                                      ("XS", "TS", "Pairs"))
        if where == change["before"]:
            base = state
        rows.extend(compare(change, base, state, study=change["placement"], strategy=where))
    result = pd.DataFrame(rows)
    # The rebuilt books must equal the two saved multi-sleeve runs.
    saved = result[result.study.eq(multi) & result.strategy.eq(THREE)].set_index("window")
    rebuilt = result[result.study.eq(change["placement"]) & result.strategy.eq("everywhere")].set_index("window")
    for tag in (change["before"], change["after"]):
        np.testing.assert_allclose(saved["net_sharpe_" + tag], rebuilt["net_sharpe_" + tag], atol=1e-10)
    result.to_csv(out / f"{name}_impact.csv", index=False)

    if name == "paxg":
        pd.DataFrame([
            role(m, "three_sleeve", books["everywhere"]), role(m, "xs_sleeve", m.normalize(sleeve["XS", now])),
            role(m, "ts_bo_sleeve", m.normalize(sleeve["TS", now]))]).to_csv(out / "paxg_position.csv", index=False)
    changed = {}
    for study in (XS_STUDY, TS_STUDY):
        a, b = (pd.read_csv(ROOT / (study + suffix) / "rolling_selection_ledger.csv").query(
            "variant == @PIT and selected").groupby("fold").model.agg(set) for suffix in suffixes)
        changed[study + now] = [int(y) for y in a.index if a[y] != b[y]]
    (out / f"{name}_impact_manifest.json").write_text(json.dumps(dict(
        windows=change["windows"], bootstrap=dict(kind="stationary, paired", mean_block_days=BLOCK, draws=DRAWS),
        walk_forward_folds_with_different_picks=changed,
        inputs={str(p.relative_to(ROOT)): digest(p) for study, file in STATE.items() for p in (
            ROOT / (study + now) / file, ROOT / (study + was) / file)}), indent=2), encoding="utf8")
    print("walk-forward folds whose picks changed", changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("change", choices=CHANGES)
    main(parser.parse_args().change)
