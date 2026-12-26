## 1. How the test is built {nav:Method}

The simulation decides each trade from information available at one daily close, fills it at the next open, and charges fees, slippage and funding. Five years of daily returns can suggest an edge of the size found here but cannot prove it.

- The results cover 1,815 days, from 1 January 2022 to 20 December 2026, on an archive of 687 Binance perpetual contracts [1].
- The archive includes 170 contracts that were delisted, and 81 of those were once in the tradable universe.
- Every trade costs 0.10% of the amount traded: 0.05% in fees and 0.05% in assumed slippage.
- The three-sleeve book, the main result, has a net Sharpe of 0.75 with a standard error of 0.44. Five years is too short to rule out luck.

{{pipeline}}

### Which coins the test may trade

The point-in-time universe is a list of coins rebuilt on the first day of each month from data that already existed that day. A contract needs at least 90 daily closes and a median daily volume of $10 million over the past 30 days. It enters at volume rank 90 or better and stays until it falls past rank 110, with at most 100 names. The gap between 90 and 110 keeps borderline coins from moving in and out every month.

The alternative is to take today's top 100 coins by fully diluted value and apply that list to all of history. This report calls it the static list. Its flaw is that a coin is on today's list partly because it survived and grew. A simulated trader in 2022 could not have known which coins those would be.

Dead coins stay in the point-in-time test for as long as they qualified. LUNA was a member for 377 days and fell 99.3% on its last day of trading, 12 May 2022. FTT never entered. Its best monthly rank was 92 against an entry limit of 90, so the test missed its collapse by two places in the ranking. The rule was not built to avoid it.

An equal-weight portfolio of the static list beat the point-in-time one in every year from 2021 to 2026, by 9 to 115 percentage points. Survivorship is only part of that gap, since one list ranks coins by volume and the other by fully diluted value. An outside study of 3,904 cryptocurrencies also found that equal-weighted portfolios are the exposed case, with a survivorship bias of 62.19% a year against 0.93% for value-weighted ones [6].

{{figure:fig01|The active list stays near its cap of 100 while delistings accumulate, so replacements keep arriving. Returns in panel B are before trading costs, and 2026 runs to 21 December.}}

### One day in the simulation

At the daily close (midnight UTC), each rule turns past prices into a forecast, a signal strength from -20 to +20. Two kinds of rule are used. EWMAC takes a fast moving average minus a slow one, scaled by volatility. A breakout rule measures where the price sits inside its recent high-low range.

Forecasts then become positions, and volatile coins get smaller ones. The positions are grouped into sleeves, each a separate strategy with its own way of using the forecasts. Inside each sleeve, a buffer leaves a position alone while it stays near its target. The allowed gap is a quarter of a typical position, and a trade goes only as far as the edge of that band. The portfolio's dollar-neutral ranking books then even out their long and short dollars, which moves every position slightly each day.

The sleeves are blended at equal expected risk, and the total is scaled to an expected volatility of 15% a year. Gross exposure, the sum of longs and shorts, is capped at twice equity. This daily scaling moves nearly every position a little and adds turnover. About half of the value the final book trades comes from changes smaller than a quarter of the position.

Trades fill at the next open, and the day's return runs from that open to the following one. A signal therefore never earns the price move that created it. Crypto trades around the clock, so that open is the same midnight as the close, and the test assumes orders are worked out and filled at once. Section 8 shows what a fill one day late costs.

If two sleeves want opposite trades in the same coin, the trades are netted first and only the difference pays costs.

> [!MECHANISM]
> Suppose the book holds $1,000 long in a coin and the new target is $1,000 short. It sells $2,000 at the next open and pays 0.10% of that, or $2. It then earns or loses the short's price move until the following open, plus or minus any funding settled while it holds the position.

### What each trade and each holding costs

The fee is Binance's current standard taker rate of 0.05%, applied to all of history [2]. The slippage figure of 0.05% (5 basis points) is an assumption that nobody has checked against real fills. Section 8 tests what happens when these numbers change.

Funding is the payment between longs and shorts that keeps a perpetual near the spot price. The test uses the actual settlement rates, 2,831,380 of them, and no membership day lacks one. Each payment is the rate times the position's value at the mark price. The archive had no mark price for 13.1% of settlements, so a trade price from the hourly or daily open stands in. That affects the size of those payments, not the rate or its sign.

### How to read a Sharpe ratio here

The Sharpe ratio is the average return divided by its volatility, both annualized, with no risk-free rate subtracted. A Sharpe of 0.75 at 15% volatility means an average gain of about 11% a year. One stretch of history gives a noisy reading of the true ratio, and the standard error measures that noise [10]: about 0.45 with five years of daily data, about 1 with one year and close to 2 with three months.

A Sharpe of 0.75 with a standard error of 0.44 is 1.7 standard errors above zero. If the strategy had no edge at all, luck would still produce a result this good about one time in twenty. The usual 95% range runs from about -0.12 to 1.62, so it includes zero as well as some very good strategies. The result is encouraging but does not settle whether the edge is real or how large it is.

The standard error also assumes the test itself is fair. It knows nothing about hindsight in the coin list, costs set too low, or the number of ideas tried before this one. Two further tools address part of that:

- The deflated Sharpe ratio asks whether a result beats what the best of several worthless strategies would show by luck [8]. For the main book it is 0.56, counting the nine books in the final comparison. The usual pass mark is 0.95, so this is weak support, and it leaves out the much larger searches described in Section 2. It is not the chance of making money.
- Bootstrap intervals compare two versions of a book. The test redraws blocks of days, 20 days long on average, 4,000 times and measures the Sharpe difference each time [9]. If the middle 95% of those differences includes zero, the change cannot be told apart from zero.

## 2. What changed as the test was corrected {nav:Corrections}

The first searches reported Sharpe ratios above 2 on a list of coins chosen with hindsight. Rebuilding the list as it stood at the time cut the average cross-sectional Sharpe by more than half, while the main trend and breakout books rose.

- The five early searches tried 570,336 configurations, all on the static list.
- Seven of the eight strategies they selected had a lower Sharpe in 2026 than in the 2024 to 2025 period used to choose them.
- Point-in-time membership lowered all 36 cross-sectional books, from an average Sharpe of 1.07 to 0.48.
- The two trend and breakout books used in the portfolio went the other way, from 0.44 to 0.61 and from 0.29 to 0.57.
- Admitting gold and correcting a cost filter later moved the three-sleeve book from 0.63 to 0.75.

### The early searches

An early search worked by trying many combinations of rule speeds, weights and sizing methods, then keeping the best. Trying more combinations raises the best score even when none of them has an edge. The studies also traded the static list, so each score contained hindsight about which coins would last.

{{table:Early searches|All on the static list, data to 18 September 2026 where recorded}}
| Study | Configurations | What it tried | Weight to give it |
|---|---:|---|---|
| Cross-sectional search | 211,200 | Ranking coins by trend and by breakout | Exploratory only |
| Trend and breakout walk-forward | 178,560 | Repeated refitting on past data | Exploratory, but a warning |
| Main grid | 108,844 | Trend, breakout and ranking rules | Exploratory only |
| Breakout search with cost filter | 70,272 | Five breakout speeds | Exploratory only |
| First scenario sweep | 1,460 | First look, best score 1.48 on the data it was fitted to | None |

The eight momentum strategies were chosen on 2024 to 2025 and then run on 2026, excluding the valuation-weighted baseline in Appendix Table 2.16. Their average Sharpe fell from 1.27 to 0.54. A fall is what selection predicts, because the best score in a large search is usually part skill and part luck, and the luck does not repeat. One year carries a standard error of about 1, so no single row proves anything, but seven falls out of eight fit that pattern.

{{table:What the early searches selected|Net Sharpe on the static list, 2026 to 18 September}}
| Selected strategy | 2024 to 2025 | 2026 | Worst 2026 drawdown |
|---|---:|---:|---:|
| Trend ranks, dollar-neutral | 2.49 | 1.32 | -14.8% |
| Trend ranks, top and bottom baskets | 2.42 | 0.00 | -11.3% |
| Breakout ranks, limited Bitcoin exposure | 1.98 | 1.30 | -11.4% |
| Trend and ranking books combined | 0.91 | 0.28 | -9.7% |
| Single breakout speed, 32 days | 0.72 | 0.40 | -21.7% |
| Five breakout speeds, equal weight | 0.66 | 0.75 | -22.0% |
| Trend and breakout blend | 0.54 | 0.10 | -13.0% |
| Trend, equal weight | 0.42 | 0.18 | -11.9% |

Dollar-neutral means equal dollars long and short. The two ranking books that still scored about 1.3 in 2026 are weak evidence too, because the static list includes coins that are large today partly because of how they did in 2026.

The early walk-forward test had already given a warning. In a walk-forward, rules are chosen only on earlier data and then traded on the next period. From 2022 to September 2026 the combined trend and breakout book scored -0.12 when it learned from all past data and 0.40 when it learned from the last 730 days. A result that swings this much with the training window is weak support.

### Moving to the coins that were tradable at the time

The current studies replaced the large searches with small, named sets of books. The cross-sectional and trend studies ran on both lists, so the effect of the coin list can be measured directly.

{{table:Current studies|January 2022 to December 2026, net of costs and funding}}
| Study | Size | Universe | Weight to give it |
|---|---:|---|---|
| Combined portfolios | 9 books | Point-in-time, plus the five pairs | Main evidence |
| Cross-sectional | 36 books | Point-in-time and static | Main evidence for this sleeve |
| Trend and breakout | 92 books | Point-in-time and static | Main evidence for this sleeve |
| Bitcoin-cross pairs | 72 variants | Five named coins against Bitcoin | Weaker: the five were chosen in 2026, with hindsight |
| Single contracts | 417 coins | Point-in-time, member days only | Descriptive, not for picking coins |

The cross-sectional sleeve ranks coins against each other, buys the strongest and shorts the weakest. A likely reason for its fall is that the static list flatters the long side. A coin that rose strongly and is still large today stays in the test, while one that rose and then collapsed is often missing.

The trend and breakout sleeve judges each coin against its own history and can be short many coins at once. A likely reason for its rise is that the point-in-time list contains more coins that went into long declines, which is where short positions earn. The equal-weight point-in-time basket lost 81% in 2022, 74% in 2025 and 52% in 2026 (annualized). The static basket lost 73%, 44% and 1%. Neither explanation was tested separately.

{{figure:fig02|Repaired Static Top-100 is the static list. Labels such as All 5 and Slow 3 say which speeds a rule uses. In the walk-forward rows, Raw Argmax holds the best past book, Regularized Top-3 averages three, and Fixed Zero-Opt never chooses. The largest fall is a trend result, which Section 4 explains.}}

The size of these effects is uncertain. For the two cross-sectional books used in the portfolio, the static list added 0.50 and 0.31 of Sharpe, with 95% intervals of [-0.25, +1.23] and [-0.44, +1.06]. For the two trend and breakout books it took away 0.17 and 0.28, with intervals of [-0.53, +0.20] and [-0.63, +0.10]. All four include zero. The 36 cross-sectional books all moved the same way, but they hold similar positions and do not count as 36 separate confirmations. Their average gap is 0.60, with an interval of [-0.10, +1.29].

> [!TAKEAWAY]
> The reason to use the point-in-time list is that it could have been traded. That holds whether it raises or lowers a given result, and every later section uses it unless it says otherwise.

### Checks and later steps

A review then found one remaining leak. The trend-rank books that weight each speed by how well it predicted returns had been fitted on 191 coin admissions that lay in the future. Removing them, along with a repair to the beta-neutral pairs (sized so Bitcoin moves cancel), changed the headline figures of 48 books. The largest change in any Sharpe was 0.013.

Three builds follow from that point, on the same prices, costs and dates:

- v2, with no gold: the three-sleeve book has a Sharpe of 0.63.
- v2 with PAXG, which admits the gold token once it qualifies: 0.64.
- v3, the current build, which also corrects the cost filter on breakout rules: 0.75.

The filter step added 0.108, with a 95% interval of [+0.005, +0.224]. It was made in December 2026, after the 2022 to 2026 results had been seen, so no part of the period is an unseen test for v3. Section 7 explains both changes.

{{figure:fig03|The shaded windows were set aside for earlier builds and are not unseen data for v3. All versions of the book spent most of 2022 and 2023 below their starting value.}}
