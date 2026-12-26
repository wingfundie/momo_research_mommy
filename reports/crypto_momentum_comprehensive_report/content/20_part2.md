## 3. Cross-sectional sleeve: ranking coins against each other {nav:Cross-section}

Ranking coins and holding the strong against the weak earned a net Sharpe of 0.64 in the form the portfolio holds. It has the highest Sharpe of the three sleeves and trades the most, so its result depends heavily on slippage.

- The cross-sectional sleeve returned 10.7% a year after costs, with a maximum drawdown of -34.1%. Its standard error is 0.45.
- All 36 research books made money. Their average Sharpe is 0.48, from 0.27 to 0.76.
- A 25% buffer, which skips small trades, cut turnover from 86 to 50 times equity a year and raised the average Sharpe from 0.44 to 0.52.
- Funding added 12.2% of equity over five years. Most of it came from rare, extreme settlements.
- If slippage is 25 basis points per side instead of the assumed 5, the Sharpe falls to 0.04.

### How a ranking book makes and loses money

Each day the rule gives every eligible coin a forecast. It buys the coins with the highest forecasts and shorts those with the lowest. Quieter coins get larger positions, so that one volatile coin does not dominate. The book is then scaled to an expected volatility of 15% a year.

Profit comes from the gap between the two sides. If the longs fall and the shorts fall further, the book still gains. It loses when leaders and laggards swap places, for example when beaten-down coins rebound faster than the recent winners. The direction of the whole market matters much less: the sleeve's beta to Bitcoin is -0.08.

The portfolio's sleeve is half a trend-rank book, which ranks coins by EWMAC (fast average minus slow), and half a breakout-rank book, which ranks them by position in the recent range. Both use Binance perpetuals from the project archive [1]. Published research also finds that momentum helps explain which cryptocurrencies earn more than others [7].

### Results across the 36 research books

The study crossed six forecast families with two hedges and three ways of trading, which gives 36 books. Breakout ranks with five lookbacks, dollar-neutral and buffered, scored highest at 0.76. The trend-rank book that the portfolio also holds scored 0.50. Each has a standard error of 0.45, so the gap between them could be luck.

These are single research books. The sleeve combines two of them and rescales to its risk target every day, which is how it arrives at 0.64. The 0.76 is also the best of 36 attempts, so part of it is probably luck.

The hedge made a small difference. Dollar-neutral books hold equal dollars on each side. Beta-neutral books cancel Bitcoin moves instead, which can leave them net long or short in dollars. The dollar-neutral books averaged 0.50 and the beta-neutral books 0.45, and dollar-neutral was ahead in 16 of 18 matched comparisons.

### Why trading less helped

Forecasts move a little every day, and following each move costs money. The study compared daily rebalancing, five-day smoothing of the target, and the 25% buffer. The buffer lets a position drift up to a quarter of a typical position from its target, then trades back only to that edge.

{{table:Trading less raised the average cross-sectional Sharpe|Averages over 12 research books each, point-in-time universe, January 2022 to December 2026}}
| Trading rule | Net Sharpe | Turnover a year | Fees and slippage, five years | Maximum drawdown |
|---|---:|---:|---:|---:|
| 25% buffer | 0.52 | 50.2x | 25.0% | -35.1% |
| 5-day smoothing | 0.46 | 54.4x | 27.0% | -35.9% |
| Rebalance daily | 0.44 | 86.2x | 42.8% | -40.5% |

The buffer and the smoothing save similar amounts of trading, but the buffer keeps more of the signal. A likely reason is that smoothing delays every trade, including the important ones, while the buffer skips small trades and lets most of a large one through at once. The advantage is modest and depends on the coin list: on the static list of today's top 100, daily rebalancing scored highest, at 1.18 against 1.03 for the buffer.

{{figure:fig06|DN and BN mean dollar-neutral and beta-neutral, and 5-Day EMA is the five-day smoothing. EWMAC No 2/8 leaves out the fastest trend rule, Slow 3 keeps the three slowest, and Breakout Mid 3 keeps the three shortest ranges. EWMAC IC-20 weights the rules by how well they ranked 20-day returns in the past. The portfolio holds the dollar-neutral versions of Breakout 5 and EWMAC No 2/8.}}

### Where the funding income comes from

A positive funding rate means longs pay shorts, and a negative rate means the reverse [4]. The two research books inside the sleeve earned 11.0% and 11.3% of equity from funding over five years, and both their longs and their shorts were net receivers.

The usual settlement contributes little. Settlements at -0.10% or lower are only 1.3% of the total, yet they supplied 7.4 of the 11.0 points in the trend-rank book and 8.7 of the 11.3 points in the breakout-rank book. In those moments shorts pay longs heavily, and both books held more of these coins long than short. The pattern fits short squeezes, where the price rises while shorts pay to stay in, but the study did not test that cause.

This income is uneven. The two sides together earned less than one point of equity in either book in 2022 and in 2025. It may not repeat.

### Does choosing the best past book help?

The walk-forward test here works a year at a time. Each January it looks only at the previous 730 days, chooses which books to hold, and trades that choice for the year. The yearly results are then joined into one record.

Three ways of choosing were compared. The first averages the top three books, scored on training Sharpe with penalties for instability and turnover, and requires that they are not near-copies of each other. The second takes the single best training Sharpe. The third never chooses and holds the dollar-neutral, buffered trend-rank book throughout.

{{table:Choosing from past results added little that can be measured|Net Sharpe out of sample, cross-sectional books, point-in-time universe, 2026 ends on 20 December}}
| Method | All years | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|
| Average of the top three | 0.59 | -0.71 | -0.20 | 1.00 | 1.88 | 0.87 |
| Best training Sharpe | 0.61 | -0.04 | -0.69 | 0.90 | 1.77 | 0.89 |
| Fixed rule | 0.50 | -1.02 | -0.55 | 1.67 | 1.95 | 0.35 |

Choosing scored about 0.1 more than the fixed rule. With a standard error of 0.45 on each figure, that is too small to count as evidence of skill in choosing. All three methods had negative Sharpes in 2022 and 2023 and positive ones afterwards. The year mattered far more than the choice of book.

### What this means for the portfolio

The sleeve lost 10.0% in 2022 and 5.3% in 2023, then gained 24.4% in 2024, 46.1% in 2025 and 6.9% in 2026. Two losing years at the start are a reason not to hold it alone.

Before costs the sleeve earned a simple average of 17.4% a year from price and funding together, and trading took 5.6 points of it. The 11.8% left compounds to 10.7%. Each extra basis point of slippage per side removes about 0.03 of Sharpe. Raising slippage from 5 to 10 basis points lowers the Sharpe from 0.64 to 0.49.

> [!TAKEAWAY]
> The ranking sleeve earns from relative moves between coins, with little dependence on Bitcoin. It trades the most of the three sleeves, so it has the most to lose if real slippage is above 5 basis points.

## 4. Trend and breakout sleeve: each coin against its own history {nav:Trend}

Following each coin's own trend, long or short, earned a net Sharpe of 0.56 in the form the portfolio holds. The short side supplied much of the profit over these five years, and a simple fixed rule beat both methods of picking a better one.

- The trend and breakout sleeve returned 9.2% a year after costs, with a maximum drawdown of -24.0%. Its standard error is 0.45.
- Halving the shorts and adding a funding filter lowered the sleeve's Sharpe from 0.56 to 0.39.
- Holding the book with the best past Sharpe each year scored -0.03 out of sample. A fixed rule scored 0.50.
- The sleeve trades 23 times equity a year, less than half the cross-sectional sleeve's 56, and still scores 0.32 at 25 basis points of slippage.

### How a trend book makes and loses money

This sleeve does not compare coins. It asks of each one whether the price has been rising or falling, then goes long or short in proportion to the strength of the signal. A coin at full forecast gets a tenth of the book's 15% risk target. Weaker signals get proportionally less, and unused risk stays in cash.

It earns when a move continues long enough to pay for the entry. It loses when prices reverse repeatedly, because the rule buys after a rise, sells after a fall, and pays costs each time. Unlike the ranking sleeve, it can be net long or net short the whole market. Over the full period its Bitcoin beta was -0.17, so it tended to gain when Bitcoin fell.

The calendar years show the effect. The sleeve gained 10.3% in 2022, when Bitcoin fell 64.2%, and 18.0% in 2026, when Bitcoin fell 47.0%. In 2024 Bitcoin rose 121.1% and the sleeve gained only 1.0%.

The sleeve is half an EWMAC trend book and half a breakout book. As single research books they scored 0.61 and 0.57. Funding cost the sleeve 5.0% of equity over five years, the opposite of the ranking sleeve.

### Why cutting the shorts hurt

A short can lose without limit when a coin jumps, so the study tested smaller shorts, no shorts, and shorts allowed only while Bitcoin itself was trending down.

{{table:Smaller shorts reduced return faster than risk|EWMAC trend research book, point-in-time universe, no funding filter, January 2022 to December 2026}}
| Size of shorts | Net Sharpe | Return a year | Volatility | Maximum drawdown | Bitcoin beta |
|---|---:|---:|---:|---:|---:|
| Full | 0.61 | 8.6% | 15.3% | -18.3% | -0.13 |
| Half | 0.50 | 5.6% | 12.5% | -14.5% | -0.06 |
| Quarter | 0.26 | 2.2% | 10.3% | -14.8% | 0.03 |
| None | 0.39 | 3.1% | 8.8% | -12.7% | 0.08 |
| Only when Bitcoin trends down | 0.57 | 7.6% | 14.6% | -19.9% | -0.09 |

Going from full shorts to none cut the EWMAC book's volatility from 15.3% to 8.8% and return from 8.6% to 3.1%. Its Bitcoin beta moved from -0.13 to 0.08. With full shorts it tended to gain when Bitcoin fell. With no shorts it tended to lose when Bitcoin fell. The breakout book's Sharpe fell from 0.57 to 0.34. The steps were uneven in the EWMAC book, where no shorts scored 0.39 against 0.26 for quarter-size shorts, a gap well within the noise.

The effect varied by period. In the trend book, removing shorts lowered the Sharpe from 0.73 to 0.63 in 2022 to 2023 and from 0.35 to 0.18 in 2024 to 2025. From January to 20 September 2026 it raised it, from 0.42 to 1.09. The final 91 days are too short to support a conclusion.

In the portfolio's version, half-size shorts turned the 2022 gain of 10.3% into a loss of 5.2%. The funding filter, which halves a position whose recent funding cost exceeds 35% a year, barely mattered: the full-short trend book scores 0.61 with it and without it. Each of these Sharpes has a standard error of about 0.45, so the ranking of short sizes is tentative. Their role as a hedge is a further reason to keep them.

{{figure:fig07|On the left, the carry filter is the funding filter, and BTC-Gated allows shorts only while Bitcoin trends down. On the right, Fixed Zero-Opt is the fixed rule, Regularized Top-3 is the average of the top three, and Raw Argmax is the best training Sharpe. Most of the damage to the last one came in 2022.}}

### The cost of picking the winner

The walk-forward procedure is the one described in Section 3, now choosing among 82 trend and breakout books. The fixed rule here is the EWMAC trend book with full shorts. It scores 0.50 in this test and 0.61 as a research book, because the walk-forward rescales every choice to 15% volatility each day. The average of the top three scored 0.38, and the best training Sharpe -0.03. Each has a standard error of about 0.45, so the order is suggestive and not proven. The table follows that last method year by year.

{{table:The best past book rarely stayed the best|Point-in-time universe, net Sharpe in the 730 training days and in the following year}}
| Year | Book with the best training Sharpe | Training | Next year | Fixed rule, next year |
|---|---|---:|---:|---:|
| 2022 | Breakout, no shorts | 1.55 | -1.74 | 0.29 |
| 2023 | Breakout, rebalanced daily | 1.19 | 0.14 | 0.65 |
| 2024 | Mid-speed breakout | 0.86 | -0.24 | -0.02 |
| 2025 | Fast breakout | 1.18 | 0.47 | 0.55 |
| 2026 | Mid-speed breakout | 0.74 | 1.09 | 1.02 |

The first pick shows the problem. Its training years, 2020 and 2021, favored a breakout book that never shorted. That book then entered 2022 with no way to profit from the decline. A likely reason for the poor overall score is that the highest training Sharpe mostly identifies the book best suited to the market that has just ended.

With 82 candidates, the top score is also partly luck, which does not carry over. Averaging three different books softens both problems, which fits its middle result. The ranking books in Section 3 suffered less, probably because they are all market-neutral and no choice among them amounts to a bet on market direction.

### Rule speed is a lead to test

Fast rules react within days and slow rules take months. Among the trend books, the mid-speed version scored 0.76 against 0.65 for fast and 0.43 for slow. Among the breakout books, mid-speed scored 0.85, fast 0.80 and slow 0.33. The groups overlap: mid-speed breakout uses the 10, 20 and 40-day ranges, and fast uses the first two. A likely reason for the weak slow rules is that they hold on too long after a trend turns.

Nobody chose mid-speed in advance, so these figures are a hypothesis for new data.

### The point-in-time list did not hurt this sleeve

Section 2 shows that moving from the static list to the point-in-time universe cut the ranking books' Sharpes. Here the scores rose, from 0.44 to 0.61 for the trend book and from 0.29 to 0.57 for the breakout book. A likely reason is that the static list omits many coins that collapsed, and a book that can short profits from collapses. The 95% intervals for both changes include zero, so the gain itself is not established.

The list also distorts the question about shorts. On the static list the trend book with no shorts scores 0.93, against 0.44 with full shorts. On the point-in-time universe the order reverses, at 0.39 against 0.61. A study of the survivors alone would have recommended dropping the shorts. It would also have hidden the cost of picking winners: holding the best training Sharpe scored 0.96 on the static list, against -0.03 here.

### What rescaling to 15% volatility did

The research books often run below their risk target, with about 74% of equity idle on average. The portfolio instead scales the sleeve to 15% expected volatility every day. That raised average gross exposure from 0.26 to 0.40 and the yearly return from 8.2% to 9.2%.

The Sharpe slipped from 0.60 to 0.56. Rescaling helped by 0.03 before costs, but turnover rose from 7 to 23 times equity a year and the extra cost took 0.07. The 95% interval for the net change is -0.30 to +0.21, so it cannot be told apart from zero.

> [!TAKEAWAY]
> The sleeve is most useful as the part of the portfolio that can earn when crypto falls. The evidence leans towards full-size shorts and a fixed rule, and gives no support for switching each year to the latest winner.

## 5. Bitcoin-cross pairs {nav:Pairs}

Trend following on coins priced in Bitcoin earned almost nothing in its original form, with a Sharpe of 0.05. The portfolio's version scores 0.39, but that gain comes from how days are weighted, and leaving out a single pair can erase it.

- The pairs sleeve returned 4.8% a year after costs, with a maximum drawdown of -17.1%. Its standard error is 0.46.
- Without ZEC/BTC the sleeve scores -0.01, and the three-sleeve book falls from 0.75 to 0.58. Without ETH/BTC the sleeve scores 0.06.
- All 36 beta-neutral variants had a negative Sharpe. Of the 36 dollar-neutral variants, 34 had a positive Sharpe, but the best reached only 0.21.
- One day, 13 July 2023, cost the sleeve 11.3% of equity.

### How a pair trade makes and loses money

A pair trade bets on a ratio. If ETH/BTC is trending up, the book buys ETH and shorts the same dollar amount of BTC. It gains if ETH beats Bitcoin, whether both rise or both fall. It loses if the ratio turns back, or if one coin jumps against the position.

The hedge removes moves the two coins share. The sleeve applies a blend of trend and breakout rules to five ratios: ETH, SOL, XRP, HYPE and ZEC, each against BTC. HYPE listed on 30 May 2025, so its pair only began trading at the end of July that year.

### What the 72 variants showed

The variants combine six forecast families, two hedges, three trading rules and a funding filter that is on or off. Dollar-neutral variants averaged a Sharpe of 0.09 and beta-neutral ones -0.22. The study does not isolate why the beta hedge did worse.

The original version of the portfolio's book, dollar-neutral and buffered with no funding filter, scored 0.05. ZEC/BTC contributed 10.4% of equity over five years and was the only pair to make money in that version. The other four together lost 8.7%, led by XRP/BTC at -4.4% and SOL/BTC at -3.7%.

{{figure:fig08|Each dot on the left is one variant, and Divergent Blend is the half-trend, half-breakout mix the portfolio uses. Profits on the right are measured before the shared Bitcoin legs are netted against each other.}}

### Why the same signals score 0.05 or 0.39

The original book lets position size follow conviction. Weak forecasts mean small positions and strong ones mean large positions. The portfolio's version scales the book to the same 15% expected volatility every day, so quiet days get a large multiplier and strong-signal days a small one.

Leverage does not explain the difference. Constant leverage multiplies gains, losses and costs alike, so it leaves the Sharpe where it was.

{{table:Constant leverage does not improve the pairs book|Same signals under three sizing rules, January 2022 to December 2026}}
| Sizing | Net Sharpe | Return a year | Volatility | Maximum drawdown |
|---|---:|---:|---:|---:|
| Original, size follows conviction | 0.05 | 0.1% | 9.1% | -16.3% |
| Original at a constant 1.65 times | 0.05 | -0.4% | 15.0% | -26.2% |
| Rescaled to 15% every day | 0.39 | 4.8% | 15.0% | -17.1% |

What changed is which days count most. The next table sorts all 1,815 days into three equal groups by the original book's expected risk. In a dollar-neutral pairs book, expected risk mostly reflects the strength of the forecasts, so the groups run from low to high conviction.

{{table:Daily rescaling gave more weight to the days that made money|605 days in each group, returns are sums of daily net returns as a share of equity}}
| Conviction | Average multiplier | Original return | Rescaled return | Original Sharpe |
|---|---:|---:|---:|---:|
| Low | 3.6x | 7.3% | 22.1% | 0.94 |
| Middle | 1.9x | 13.8% | 27.3% | 1.06 |
| High | 1.3x | -18.7% | -20.5% | -0.88 |

In the original book, the two calmer groups earned 21.1% and the strongest-signal group lost 18.7%, leaving almost nothing. Rescaling more than doubled the first two results, to 49.4%, while the loss on strong-signal days barely grew.

> [!MECHANISM]
> The rescaled book does better because it cares less about how strong the signal is. It gained in this sample because strong pair signals happened to lose money.

The evidence is weak for three reasons. The 95% interval for the improvement runs from +0.01 to +0.64, so it only just excludes zero. The link between the daily multiplier and the next return is tiny, with a correlation of 0.02. The trend-only version of the same book also improved, from 0.05 to 0.32, but its interval includes zero.

A trend rule is also supposed to work better when its signal is stronger, and here the reverse happened. Unless that has a lasting cause, the 0.39 could shrink towards the original 0.05.

### How much rests on one pair

The five pairs were named in 2026, when ZEC's rise was already known. No rule fixed in 2022 chose them, and HYPE was not listed until 2025, so this sleeve carries the hindsight that the monthly coin list removes elsewhere. To measure how much that matters, the pairs study was rebuilt five times for this report, each time without one pair.

{{figure:fig14|The dashed line marks the current book. Each lower row on the left rebuilds the pairs study without one pair and blends it as before. The rescaled sleeve on the right is the version the portfolio holds.}}

Without ZEC/BTC the pairs sleeve scores -0.01, whether the study is rebuilt or that pair's trades are simply deleted. The three-sleeve book falls from 0.75 to 0.58, with a 95% interval for the change of [-0.40, +0.02], and its maximum drawdown grows to 30.3%. The two-sleeve book achieves a similar Sharpe without any pairs. The case for retaining the pairs sleeve depends heavily on ZEC.

Removing the best performer after the fact usually lowers a result. Leaving out SOL/BTC instead would raise the three-sleeve Sharpe to 0.83. With only five pairs, one coin can decide the answer in either direction.

Deleting ETH/BTC's trades and leaving the other positions unchanged gives the pairs sleeve a Sharpe of 0.42. Simply rescaling those four positions each day to restore the risk target takes it to 0.05. Rebuilding the sleeve without ETH/BTC gives 0.06. Daily risk rescaling accounts for most of the decline. Changes in relative sizing, caps and buffering together make a much smaller difference.

The comparison uses the same dates for all three versions, ranked by how much the rebuild enlarged the four positions relative to deletion alone. On the 605 days when the remaining positions increased most, their average size was 2.1 times as large. Their cumulative loss on those days rose from 24.2% to 48.4% of equity. Rescaling alone produced a 47.8% loss on those same days. These losses are sums of daily net returns.

### One day in July 2023

On 13 July 2023 XRP rose 73.3% from one open to the next. The original book was short XRP at 9.9% of equity and lost 8.0% that day. The rescaled book lost 11.3%. Without that day the Sharpes would be 0.25 and 0.58.

Dropping the worst day after the fact would flatter the strategy, but it shows the exposure. One jump in one coin cost more than two average years of profit, and the Bitcoin hedge gives no protection against a move in the other coin.

### What this means for the portfolio

Pairs are best kept on trial. Their Bitcoin beta is only -0.03, but the return is uncertain, rests on ZEC and falls to a Sharpe of 0.08 at 25 basis points of slippage. Section 6 shows what they add to the combined book: lower volatility and a smaller drawdown, with no gain in Sharpe.
