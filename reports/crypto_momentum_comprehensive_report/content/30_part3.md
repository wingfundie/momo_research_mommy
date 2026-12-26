## 6. The combined portfolio {nav:Portfolio}

Three modest sleeves make one better book because their losses do not all fall on the same days. The three-sleeve book has a net Sharpe of 0.75 with a standard error of 0.44, and it spent most of its first two years below its starting value.

- One dollar grew to $1.84 over 1,815 days, a compound return of 13.1% a year after fees, slippage and funding.
- The sleeves average a Sharpe of 0.53 alone. Low correlation between them explains most of the step to 0.75.
- The largest loss from a peak was 27.1%, with 695 days from peak to recovery and 241 from trough to recovery.
- 2025 returned 41.0%. The other four years together multiplied the dollar by about 1.31.
- Pairs leave the Sharpe unchanged, at 0.75 with them and 0.76 without. They reduce volatility, and the smaller drawdown depends on ZEC (Section 5).

{{scorecard}}

### How the sleeves are joined

Each sleeve earns from a different feature of prices. The cross-sectional sleeve (XS) depends on which coins beat the others. The trend and breakout sleeve (TS/BO) depends on each coin's own direction. The pairs sleeve depends on five coins against Bitcoin.

Each day the three are scaled to the same expected volatility and added together. The sum is then scaled to an expected 15% a year. Gross exposure, longs plus shorts, averaged 1.06 times equity and reached its cap of twice equity on 0.3% of days.

If two sleeves want opposite trades in the same coin, only the difference is sent to the market. This netting saves 5.4 times equity in turnover a year. It lifts the Sharpe from 0.72 to 0.75 with no change in the signals.

{{figure:fig04|Sym means full-size shorts, and Asym + Carry means half-size shorts with the funding filter. The combined line ends above every sleeve even though each sleeve targets the same volatility. Its negative correlation with Bitcoin comes mainly from the trend and breakout sleeve, which can be net short.}}

### Why the sum beats the parts

When sleeves are held at equal risk, average return stays the same but part of the volatility cancels. The amount that cancels depends on correlation. With an average correlation of 0.36, three sleeves earn 1.32 times the Sharpe of the average sleeve. That takes 0.53 to 0.70.

Two smaller steps cover the rest. Resizing the whole book every day, instead of holding a fixed mix, brings it to 0.72. Netting brings it to 0.75.

{{table:From sleeve Sharpe to book Sharpe|Net Sharpe, January 2022 to 20 December 2026}}
| Step | Three-sleeve book | Two-sleeve book |
|---|---:|---:|
| Average sleeve Sharpe | 0.53 | 0.60 |
| Average correlation | 0.36 | 0.48 |
| Diversification multiplier | 1.32 | 1.16 |
| Sharpe implied by the two lines above | 0.70 | 0.70 |
| After daily resizing | 0.72 | 0.73 |
| After netting | 0.75 | 0.76 |

The table also shows why pairs do not raise the Sharpe. They bring the correlation down, but their own Sharpe of 0.39 brings the average down too, and the two effects cancel. Three sleeves minus two is -0.005, with a 95% interval of [-0.37, +0.34], so the change cannot be told apart from zero.

What pairs do change is the ride. Volatility falls from 19.5% to 18.7% and the maximum drawdown from 30.6% to 27.1%. The price is 0.7 percentage points of compound return a year.

Almost all of the drawdown advantage disappears without ZEC/BTC. Rebuilt with the other four pairs, the three-sleeve book has a Sharpe of 0.58 and a drawdown of 30.3%, against 30.6% without pairs (Section 5). The two-sleeve book matches the current Sharpe with no hand-picked coins, so it is the one to run on paper first. It is not free of hindsight either, because 0.14 of its 0.76 comes from the filter correction in Section 7.

### What the path looked like

The good years came from different places. In 2022 the trend and breakout sleeve made 10.3% while the cross-sectional sleeve lost 10.0%. In 2024 and 2025 the cross-sectional sleeve led, with Sharpes of 1.35 and 2.01. An owner of any single sleeve would have waited through long stretches in which another was doing the work.

{{figure:fig05|Sym and Asym mean full-size and half-size shorts. The research windows on the left keep the labels used by earlier builds. The current cost filter was chosen in December 2026 after all of these results had been seen, so no window is an unseen test of the current build.}}

Diversification did not prevent a long loss. The three-sleeve book peaked on 25 January 2022, fell until 24 April 2023 and set a new high on 21 December 2023. The starting dollar was worth less than a dollar as late as 17 December 2023. Bitcoin's worst loss was much deeper, at 66.9%, but a 695-day wait from peak to recovery is still hard to hold through.

{{figure:fig13|38 of 60 months were positive and the median month made 1.3%. The best was October 2025 at +16.0% and the worst was January 2023 at -11.6%.}}

The five-year average hides a wide range. The Sharpe measured over any 365 days ran from -1.19 to 2.69. The last 91 days, from 21 September to 20 December 2026, show -0.03 with a standard error near 2. That window is too short to support any conclusion.

### The book ran hotter than its target

The target is 15% volatility and the book realized 18.7%, about a quarter more. The risk model estimates volatility from recent weeks, and those estimates were too low for every book that holds the XS or TS/BO sleeve. Losses were larger than a true 15% book would have had. Cutting all positions to about 0.80 of their size would have met the target on average, and would leave the Sharpe about the same.

> [!TAKEAWAY]
> The case for the combined book rests on the correlations between sleeves, which are measured on 1,815 days, more than on any one sleeve's Sharpe. The return itself is far less certain, as Section 1 explains.

## 7. Gold and the breakout cost filter {nav:Gold and filter}

Adding gold changed the result by 0.01 of Sharpe. Correcting the filter that decides which breakout speeds may trade added 0.11, but that correction was made after the same data had been seen.

- PAXG, the gold token, joined the universe on 1 July 2025. Its effect on the three-sleeve Sharpe is +0.010, with a 95% interval of [-0.026, +0.050].
- The corrected filter's effect is +0.108, with an interval of [+0.005, +0.224]. In the two-sleeve book it is larger, +0.141 with an interval of [+0.018, +0.273].
- Bitcoin's 20-day breakout rule was allowed on 15.2% of eligible days before the correction. It is now allowed on 100% in the trend and breakout sleeve and 65.3% in the cross-sectional sleeve.
- Using no filter at all gives 0.77, against 0.75 for the corrected one.

### Gold

PAXG had to meet the same rules as any other contract. It listed on 27 March 2025, completed its 90th daily close on 24 June and entered at the next monthly review, ranked 66th by volume. The earlier build had left gold out by choice. The current build includes it in every sleeve that uses the full universe, from July 2025 onward only.

Gold is useful in principle because it moves on its own. The returns of a trend rule on PAXG have a correlation of -0.01 with the same rule on 61 crypto contracts. It added 2.2% of equity to the three-sleeve book over 538 days. That is one instrument among about 90, present for less than a third of the test, so a small change in Sharpe is what the arithmetic allows.

### How the filter works

A breakout rule can use a short or a long price range. A 10-day range changes quickly and a 160-day range changes slowly, so fast rules trade far more often. At the start of each quarter the filter checks each speed against a cost budget using the last completed close. It may trade only if its yearly trading cost is at most 15% of the coin's yearly volatility, because volatility is what the rule earns on.

> [!MECHANISM]
> A round trip costs 0.20%, a buy and a sell at 0.10% each. At 50.0 round trips a year, the old assumption for the 20-day rule, trading costs 10.0% a year and the coin needs volatility of at least 66.7% to qualify. The trend sleeve recorded 22 round trips a year, so the rule costs 4.4% and needs 29.3% volatility. The ranking sleeve recorded 32, so it costs 6.4% and needs 42.7% volatility. That higher threshold means Bitcoin qualifies less often in the ranking sleeve. Bitcoin's volatility over the study was 51.2%.

The old filter took its number of round trips from a published table for futures. A public simulation by the same author gives similar figures: 88.9 a year for the 10-day rule and 41.3 for the 20-day rule [5]. Those numbers did not describe these books. The 25% buffer removes many small trades here.

Measured on 2020 and 2021 data, before the test begins, the 10-day rule made 48.2 round trips a year in the trend and breakout sleeve and 68.4 in the cross-sectional sleeve. The filter had assumed 106.5. It was charging the fast rules for trades they would not make, and so it switched them off. Across all coins, the 10-day rule went from being allowed on 22.2% of eligible days to 89.3% in the trend and breakout sleeve.

{{figure:fig09|Most of the gain comes from the trend and breakout sleeve, where the correction alone adds 0.080. Gold's largest weight was 28.7% of equity, on 12 September 2025, and it passed 20% on only three days.}}

### What the correction is worth

The gain depends partly on the new table. Halving the measured figures keeps all of it, at 0.76. Doubling them retains about 30% of the gain, at 0.676 against 0.644 under the old filter. Removing the filter gives 0.77, which cannot be told apart from the current build. The benefit comes from letting the fast rules trade. The filter itself adds nothing measurable at these cost levels.

{{table:Three-sleeve book under other filter settings|Net Sharpe and change from the current build, January 2022 to 20 December 2026}}
| Round trips assumed | Net Sharpe | Change | 95% interval |
|---|---:|---:|---:|
| Measured (current build) | 0.752 | n/a | n/a |
| No filter | 0.770 | +0.018 | [-0.037, +0.075] |
| Measured, halved | 0.761 | +0.009 | [-0.038, +0.056] |
| Measured, doubled | 0.676 | -0.076 | [-0.186, +0.026] |
| Published futures table (earlier build) | 0.644 | -0.108 | [-0.224, -0.005] |

The lower end of the filter's interval is only just above zero. The change was also made in December 2026, with the 2022 to 2026 results already known. The reasoning would hold without those results, since the new figures come from earlier data, but the size of the gain still needs confirming on new data.

## 8. Trading costs {nav:Costs}

The fee rate is the actual current one, applied to every past trade. It is not a record of fees paid at the time, and the slippage figure beside it is an assumption that nobody has measured.

- Every trade pays 0.10% of its value: a 0.05% taker fee and 0.05% (5 basis points) of slippage.
- Costs take 4.5% a year from the 18.6% the three-sleeve book earns before costs, about a quarter. These are simple averages, and the 14.1% left compounds to 13.1%.
- Each extra basis point of slippage costs about 0.024 of Sharpe.
- The average return reaches zero when fees and slippage together cost 41 basis points per side, about four times what was charged.

### Were actual fees used

Partly. Account-level rates were read from the exchange for 99 of the 687 contracts, and those 99 carry 61.8% of the value traded. The other contracts use Binance's published standard rate [2]. Both are 0.05% for taker orders, the kind that fill at once against the book, so the split has no effect on the result.

What is missing is history. A 2019 notice set the taker rate at 0.040% [3], and no public date was found for the rise to 0.05%. Early trades may therefore be charged slightly too much. Applying 0.04% to every year would give a Sharpe of 0.78, so this gap is worth about 0.02.

Funding is on firmer ground. Binance takes no cut of it [4], and the study uses the settlements in the archive [1]. They added 0.59% a year to the three-sleeve book. Trading fees and slippage matter about eight times as much.

### Slippage decides more than fees

Slippage is the gap between the price the test assumes and the price an order gets. The test uses a flat 5 basis points for every coin, every order size and every market condition. In practice small contracts and busy opens probably cost more, and Bitcoin probably costs less. Neither has been checked.

{{figure:fig10|The cross-sectional sleeve loses the most as slippage rises because it trades 55.5 times equity a year, against 23.2 for the trend and breakout sleeve. Both hollow markers still assume 5 basis points of slippage. They sit at 4.0 and 4.5 basis points on the horizontal axis because cutting the fee by 1.0 basis point per side (historical rate) or 0.5 (BNB discount) has the same effect as cutting one-way slippage by that amount. On the right, Naive Separate has each sleeve trading alone, and Crossed Netted offsets their trades first.}}

At 10 basis points the three-sleeve Sharpe is 0.63, and at 25 it is 0.27. No plausible change in fees moves it that far.

{{table:Three-sleeve book under other cost assumptions|Trades held fixed, January 2022 to 20 December 2026}}
| Case | Taker fee | Slippage | Net Sharpe | Return a year |
|---|---:|---:|---:|---:|
| As tested | 0.05% | 5 bps | 0.75 | 13.1% |
| 10% discount for paying in BNB | 0.045% | 5 bps | 0.76 | 13.4% |
| Rate from the 2019 notice | 0.04% | 5 bps | 0.78 | 13.6% |
| Slippage of 2 bps | 0.05% | 2 bps | 0.82 | 14.7% |
| Slippage of 10 bps | 0.05% | 10 bps | 0.63 | 10.6% |
| Slippage of 25 bps | 0.05% | 25 bps | 0.27 | 3.3% |
| No fees or slippage | 0.00% | 0 bps | 0.99 | 18.4% |

### What a late fill costs

The test fills each order at the open that follows the signal's close. On a market that never shuts, that is the same moment, midnight UTC. A live system needs time to download prices, compute targets and send orders. The live refresh files of late December are stamped at about 05:35 UTC, more than five hours after that open.

{{table:Delaying targets by one day|Net Sharpe under the same trading cost and funding rules, January 2022 to 20 December 2026}}
| Book | Filled at the open | One day late | Change | 95% interval |
|---|---:|---:|---:|---:|
| Three-sleeve book | 0.752 | 0.489 | -0.263 | [-0.420, -0.100] |
| Two-sleeve book | 0.757 | 0.492 | -0.265 | [-0.429, -0.098] |
| Cross-sectional sleeve | 0.643 | 0.444 | -0.199 | [-0.387, -0.002] |
| Trend and breakout sleeve | 0.558 | 0.329 | -0.229 | [-0.413, -0.055] |
| Pairs sleeve | 0.389 | 0.246 | -0.143 | [-0.332, +0.015] |

The check shifts each target by a day and skips fills with no opening price. It charges for closing trades, including exits at the last available close, and applies midnight funding to positions carried into the day. The three-sleeve book's compound return falls to 7.78% a year and its maximum drawdown reaches 30.17%.

The interval for the ranking sleeve ends just below zero. Only the pairs sleeve's interval includes zero. A full day is a harsh test, and the cost of a five-hour delay remains unmeasured.

### Maker orders

Maker orders wait in the book and pay 0.02% [2]. If every trade paid that rate with slippage unchanged, the Sharpe would be 0.82. The figure is hypothetical, because the test does not model orders that never fill, and those are likely to be the ones where the price is already moving away.

### Small accounts

The book is spread thinly. It holds about 99 positions at a time, and the median one is 0.6% of equity. Binance refuses orders below a minimum value, which was $5 for most contracts and $50 for Bitcoin on 21 December 2026 [1]. For the 18 symbols missing from that Binance exchange snapshot, covering 5,366 original orders, the simulation uses the standard $5 minimum.

{{table:Leaving out orders below the exchange minimum|Three-sleeve book, January 2022 to 20 December 2026. Small gaps wait until they reach the minimum}}
| Account size | Orders too small | Share of value traded | Net Sharpe | Return a year |
|---|---:|---:|---:|---:|
| $1,000 | 96.8% | 72.9% | 0.70 | 11.0% |
| $2,500 | 86.4% | 44.2% | 0.79 | 13.6% |
| $10,000 | 52.1% | 10.1% | 0.78 | 13.7% |
| $100,000 | 9.7% | 0.2% | 0.75 | 13.1% |

At $10,000 half of the orders are too small to place, but they carry only a tenth of the value traded. Leaving them out does no harm, with a Sharpe of 0.78 against 0.75 for the full book. The $1,000 account scores lower, by an amount that cannot be told apart from zero.

The shares measure blocked orders against all original orders by count and value. Closing trades are exempt and never count as blocked. The gross cap trims only orders that increase exposure, and increases below the minimum wait. The test holds account size constant and ignores contract step sizes. Large accounts have the opposite problem, moving the price with their own orders, which the test does not model.

## 9. Individual contracts and current signals {nav:Contracts}

Most single-coin rules earned modest Sharpes in this sample. The typical coin's trend return was negative in three of the five years. The short sample also makes each estimate unreliable.

- On eligible days only, the median net trend Sharpe is 0.075 across 158 contracts with at least 365 such days. Breakout scores 0.193 across 153. Including post-eligibility exits leaves trend at 0.075 and lowers breakout to 0.191 (Appendix Table 10.9).
- Bitcoin's trend Sharpe is 0.61 with a standard error of 0.44, one of the better results among large coins.
- Ninety coins behave like about 2.3 independent bets.
- First-half and second-half coin Sharpes showed no statistically reliable relationship in this sample. The rank correlations are -0.06 and -0.13.
- On the 22 December 2026 reading, 81 of 90 trend forecasts were negative.

### Why the individual Sharpes are so low

1. Single-market results were modest. Across 67 markets since 1880, trend following averaged a Sharpe of about 0.4 per market before costs [11]. Most large coins here sit between 0.2 and 0.6.
2. Most of these years were poor for it. The typical coin's trend Sharpe was 0.24 in 2022 and 0.41 in 2026, the two years when Bitcoin fell most. In 2023, 2024 and 2025 it was slightly below zero. On Bitcoin the same rule had scored 1.21 in 2020 and 2021.
3. Fees and slippage reduced the median trend Sharpe from 0.101 to 0.075 and Bitcoin's from 0.648 to 0.608. Both comparisons include funding before and after trading costs.

The short sample does not lower a Sharpe, but it makes each one unreliable. A coin with five years of data has a standard error of about 0.45, and a coin with one year has about 1. A true 0.4 can easily show up as 0 or 0.8.

Adding coins helps less than it seems, because their trend returns have an average correlation of 0.44. With equal weights and comparable volatilities, ninety coins would multiply the average Sharpe by roughly 1.5, against about 9.5 for ninety unrelated markets. The low correlation between the sleeves in Section 6 does more for the book than adding further coins to one rule.

{{table:One coin at a time|Net Sharpe on eligible days to 20 December 2026, 15% volatility target; buy and hold is after funding}}
| Coin | Days | Trend | Standard error | Breakout | Buy and hold |
|---|---:|---:|---:|---:|---:|
| BTC | 1,815 | 0.61 | 0.44 | 0.47 | 0.13 |
| ETH | 1,815 | 0.37 | 0.45 | 0.24 | 0.00 |
| SOL | 1,815 | 0.48 | 0.44 | 0.59 | 0.30 |
| BNB | 1,815 | 0.40 | 0.44 | 0.63 | 0.32 |
| XRP | 1,815 | 0.33 | 0.44 | -0.12 | 0.31 |
| LTC | 1,815 | -0.24 | 0.45 | -0.04 | -0.06 |
| HYPE | 476 | -0.61 | 0.87 | -0.11 | 0.72 |
| PAXG | 538 | 1.14 | 0.88 | 1.34 | 0.18 |

Trend here means EWMAC. Bitcoin's buy-and-hold figure of 0.13 is lower than the 0.26 in Section 6 because this table deducts the funding a long position pays. PAXG has the highest figures in the table and one of the widest errors. Its 538 days are not enough to call gold a better trend market than Bitcoin.

### Past winners did not stay winners

Only 1.3% of the contracts with a year of data have a trend Sharpe more than two standard errors above zero. Chance alone would produce about 2.3%. Keeping the coins with the best history would therefore mean selecting on noise, and the split-half test finds no link between the two periods.

{{figure:fig11|The bars around each coin show one standard error on either side. They overlap so much that the order of the coins carries little information.}}

### Which contracts made the money

The three-sleeve book traded 433 contracts. ZEC added 13.8% of equity and Bitcoin 9.9%, together about a third of the 69.9% total. The ten largest winners made 52.8% and the ten largest losers cost 21.1%, so gains were more concentrated than losses. These are sums of daily returns, so they do not compound to the $1.84 in Section 6.

ZEC shows why a contribution is not a verdict on a coin. Its standalone trend Sharpe is -0.11. Nearly all of its profit came from the pairs sleeve: 13.6% of equity before trading costs, against 0.7% from trend and breakout and 0.3% from ranking. The pair was chosen after ZEC had risen, so this is the part of the book most open to hindsight (Section 5).

### Reading for the 22 December 2026 open

This is a dated output of the model and not trading advice. Forecasts run from -20 to +20. Using closes through 21 December, the average trend forecast was -7.9 and 82 of 89 breakout forecasts were negative. ONDO was at the lower limit of -20.0, Bitcoin at -14.3, and VVV had the highest reading at +6.9.

{{figure:fig12|The contributions cover the full study. The right panel draws on 90 trend forecasts and 89 breakout forecasts for the 22 December 2026 open. Each forecast describes a single coin. The portfolio combines signals across sleeves before sizing its positions.}}

The book was much less bearish than its forecasts. From the 21 December open it held longs of 37.3% of equity and shorts of 50.1%, a net short of 12.7%. Bitcoin was the largest single position, at -16.4%, and 14.0 points of that were the Bitcoin side of the five pairs. ETH was held long at 6.6%, although its trend forecast at the next close was -8.5. The long comes from the ETH/BTC pair, which only asks whether ETH is beating Bitcoin. The other two sleeves were slightly short ETH.

## 10. What the evidence supports, and what comes next {nav:Limits}

The evidence supports building and watching the diversified book. It does not yet prove that the book makes money, and more searching on the same five years cannot settle that.

- The three-sleeve Sharpe of 0.75 has an approximate 95% range of -0.12 to 1.62.
- If the true Sharpe is 0.75, it takes about 7.1 years of data before the expected result stands two standard errors above zero. Even then the chance of clearing that bar is only about even. The study has 5.0 years.
- The live system runs a different model, and the Sharpes it advertises are not supported by the point-in-time tests.

{{table:What can be claimed|Grades reflect the tests in this report, January 2022 to 20 December 2026}}
| Claim | Grade | Evidence |
|---|---|---|
| The static list flattered the cross-sectional books | Likely, size uncertain | All 36 fell on the point-in-time universe, by 0.60 on average [-0.10, +1.29] |
| The sleeves diversify each other | Well supported | Correlations of 0.28 to 0.48 over 1,815 days |
| The three-sleeve book has a positive Sharpe after costs | Tentative | 0.75, standard error 0.44, before slippage and delay are measured |
| Letting faster breakout rules trade helps | Tentative | +0.108 [+0.005, +0.224], chosen after seeing the data |
| Pairs raise the book's Sharpe | Not shown | -0.005 [-0.37, +0.34], and the smaller drawdown depends on ZEC |
| Gold raises the book's Sharpe | Not shown | +0.010 [-0.026, +0.050] over 18 months of membership |
| Past winners can be picked in advance | Not shown | Coin rank correlation -0.06; choosing the best past trend and breakout rule gave -0.03 |
| The live model can repeat the static backtest Sharpes of 2.09 in validation and 1.63 in the holdout | Not shown | Closest point-in-time books score 0.48 to 0.59 |

### Limits that apply to every result

The history has been used many times. The deflated Sharpe of 0.56 allows for only the nine books in the final comparison. The early searches tried 570,336 configurations, and what was learned there shaped the later designs. The five pairs were chosen in 2026, and without ZEC/BTC the three-sleeve Sharpe is 0.58. The two-sleeve book avoids that hindsight and scores 0.76, but it scored 0.62 before the filter correction, which was made after the results were seen.

The test covers one exchange and one five-year path. Bitcoin fell 64.2% in 2022, rose 155.9% in 2023 and fell 47.0% in 2026, so the window does contain different markets. It still holds only a few large turning points, and trend books depend on how those unfold. Order size and market impact are not modelled, so the figures say nothing about how much money the book could run. Margin calls, liquidation and a failure of the exchange are outside the test as well.

### State of the live system

The live system runs a single cross-sectional book, without the other two sleeves. The quoted Sharpes of 2.09 in validation and 1.63 in the holdout come from a historical backtest on the static universe. When checked on the morning of 26 December 2026, the data refresh was complete through the 24 December candle, but the dashboard publish had failed the day before. Eleven of the first 25 days of December have no saved export.

### Next steps, in order

1. Measure slippage and delay together. For each order, log the coin, side, quantity, midnight UTC open, submission and fill timestamps, market midpoint at submission and volume-weighted fill price. Measure price drift from midnight to the submission midpoint, then execution shortfall from that midpoint to the fill price, allowing for trade direction. This separates the cost of delay from the slippage assumption that puts Sharpe at 0.82 for 2 basis points or 0.63 for 10. The live system trades only a ranking book, so reweight the observations by coin and order size for the combined book.
2. Repair the publish step and the missing exports, and replace the advertised Sharpes with point-in-time figures. This settles whether the dashboard is current and gives live results a fair benchmark.
3. Freeze the current build and run it on paper from a fixed date, with no rule changes. Track the two-sleeve book as the main line and the pairs beside it. This is the only test that settles whether the book works on data nobody has seen. Roughly two more years would bring the combined record to 7.1 years. At a true Sharpe of 0.75, about 7.1 years of new data would give roughly even odds of clearing the two-standard-error threshold.
4. Recalibrate the risk model on past data only and check it against new days. This settles whether the book can hold its 15% target. It should make losses smaller but is not expected to raise the Sharpe.
5. Write down the open questions before looking at new results: whether the mid-speed rules in Section 4 are better, and whether pairs earn their place. The frozen record then answers them without another search.
