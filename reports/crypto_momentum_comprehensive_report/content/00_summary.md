---
kicker: CRYPTO MOMENTUM RESEARCH
title: A modest edge in crypto momentum,
accent: promising but not yet proven.
dek: Five years of backtests on the coins that could be traded at the time, with fees, funding and assumed slippage charged. Combining strategies gives the best-supported result, but five years cannot prove it and real trading costs are unmeasured.
tags: 1 January 2022 to 20 December 2026 | 1,815 daily returns | 687 perpetual contracts | 9 strategy books compared | Costs of 0.10% per side
---

## Summary {nav:Summary}

A book that combines three momentum strategies earned a net Sharpe of 0.75. That is encouraging, but five years of data cannot rule out luck, and the cost of real execution has not been measured.

{{metrics}}

The tests cover three ways to trade momentum on Binance perpetuals, called sleeves in this report. The first ranks coins against each other, the second follows each coin's own trends and breakouts, and the third trades five coins against Bitcoin. Each month the first two choose from a list built only with data available that day, so coins that later collapsed are included while they qualified.

The three-sleeve book's approximate 95% Sharpe interval runs from -0.12 to 1.62. Its deepest drawdown lasted 695 days from peak to recovery, including 241 days from the trough. Paper-trade the two-sleeve book first. Its net Sharpe was 0.76, up from 0.62 before the filter correction, and both sleeves select coins by rule. The correction came after the results were known. Measuring real fills will teach you more than another search through the same five years.

### What the tests found

1. **Combining the strategies gave the best-supported result.** The three-sleeve book returned 13.1% a year, with a Sharpe of 0.75 and a standard error of 0.44. Its sleeves scored 0.64, 0.56 and 0.39 alone (Section 6).
2. **Hindsight flattered the ranking books and the pairs.** Using the coins tradable at the time cut the ranking books' average Sharpe from 1.07 to 0.48 (Section 2). The five pairs were picked in 2026, after ZEC had risen. Without ZEC/BTC the pairs sleeve scores -0.01 and the three-sleeve book falls to 0.58 (Section 5).
3. **Trading less helped, and picking past winners gave no reliable gain.** Ignoring small position changes raised the average ranking Sharpe from 0.44 to 0.52. Holding the best past ranking book scored 0.61 against 0.50 for a fixed rule, a gap too small to count (Section 3). Holding the best past trend or breakout book scored -0.03 against 0.50 (Section 4). Coins that did well in the first half of the study did no better in the second (Section 9).
4. **The cost filter mattered more than gold.** Correcting a filter that had shut out fast breakout rules added 0.11 of Sharpe, with a 95% interval of [+0.005, +0.224]. The fix was made after these results had been seen. Gold added 0.01, which cannot be told apart from zero (Section 7).
5. **Execution is the largest unknown you can measure soon.** Fees use Binance's current 0.05% rate for every year, and the 5 basis points of slippage is an assumption. At 10 basis points the Sharpe is 0.63. Filling every trade one day late cuts it to 0.49 (Section 8).
6. **The evidence does not carry over to the live system.** The live system runs a single ranking book. Its quoted Sharpes of 2.09 in validation and 1.63 in the holdout are historical backtest results from the static universe. The closest tests on the coins tradable at the time score 0.48 to 0.59. No part of the five years is an unseen test of the current build (Section 10).

### What would change this conclusion

- **Measured slippage.** Compare the average on live orders with the assumed 5 basis points. At 25 the Sharpe falls to 0.27, and at about 41 basis points per side for fees and slippage together the average return is zero.
- **The cost of real delay.** Rerun the test with fills at the time live orders go out, and compare the Sharpe with 0.75 for fills on time and 0.49 for fills a day late.
- **A record on new data.** Freeze the rules and compare the Sharpe on new days with 0.75. At that level, the full record would reach two standard errors above zero after roughly two more years under the usual approximation.
