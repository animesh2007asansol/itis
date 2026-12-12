# CUPID always-up / always-down scan
1677 sessions, 2020-01-01 to 2026-12-03. Rules found on data before 2024-09-27, then checked on later data.

## next_day_green (close>open)
- Base rate: 39% (before split) / 47% (after)
- 100% rules found: 55  |  expected from pure luck: ~8
- Of the 100% rules with 3+ later cases: 0/11 stayed perfect
- Rules passing both periods: 48  |  active on last candle: 0
  - DOWN: lower_wick>=50% & higher_high & NOT above_20dma  train 93% (n=15), later 100% (n=8), worst -8.9%
  - DOWN: higher_high & NOT lower_wick<50% & NOT above_20dma  train 88% (n=17), later 100% (n=8), worst -8.9%
  - DOWN: higher_high & NOT lower_wick<30% & NOT upper_wick<50%  train 82% (n=33), later 100% (n=6), worst -11.7%
  - DOWN: lower_wick>=50% & higher_low & NOT above_20dma  train 85% (n=20), later 100% (n=6), worst -9.0%
  - DOWN: higher_low & NOT lower_wick<50% & NOT above_20dma  train 82% (n=22), later 100% (n=6), worst -9.0%

## next_day_close_up
- Base rate: 48% (before split) / 56% (after)
- 100% rules found: 6  |  expected from pure luck: ~2
- Of the 100% rules with 3+ later cases: 0/3 stayed perfect
- Rules passing both periods: 2  |  active on last candle: 0
  - UP: prev_green & NOT body<40% & NOT lower_wick<50%  train 92% (n=12), later 100% (n=3), worst -1.6%
  - UP: NOT body<40% & NOT lower_wick<50% & NOT prev_red  train 82% (n=22), later 100% (n=3), worst -4.9%

## close_up_in_5d
- Base rate: 50% (before split) / 61% (after)
- 100% rules found: 0  |  expected from pure luck: ~6
- Of the 100% rules with 3+ later cases: 0/0 stayed perfect
- Rules passing both periods: 4  |  active on last candle: 0
  - UP: upper_wick<10% & lower_wick<30% & near_20d_high  train 92% (n=13), later 85% (n=26), worst -4.3%
  - UP: upper_wick<10% & near_20d_high & NOT lower_wick>=30%  train 92% (n=13), later 85% (n=26), worst -4.3%
  - UP: lower_wick<30% & near_20d_high & NOT upper_wick>=10%  train 92% (n=13), later 85% (n=26), worst -4.3%
  - UP: gap_down<-0.5% & higher_low & range_expanding  train 91% (n=11), later 80% (n=5), worst -5.0%

## close_up_in_20d
- Base rate: 52% (before split) / 69% (after)
- 100% rules found: 11  |  expected from pure luck: ~6
- Of the 100% rules with 3+ later cases: 3/6 stayed perfect
- Rules passing both periods: 13  |  active on last candle: 0
  - DOWN: NOT green & NOT red & NOT near_20d_high  train 100% (n=11), later 100% (n=3), worst +0.4%
  - DOWN: NOT green & NOT red & NOT above_5dma  train 100% (n=8), later 100% (n=3), worst +0.4%
  - DOWN: NOT green & NOT red & NOT up_5d  train 100% (n=8), later 100% (n=3), worst +2.8%
  - UP: close_top30% & gap_down<-0.5% & prev_green  train 84% (n=19), later 92% (n=13), worst -94.8%
  - UP: close_top30% & gap_down<-0.5% & NOT prev_red  train 84% (n=19), later 92% (n=13), worst -94.8%

Not investment advice. Past patterns can fail.
