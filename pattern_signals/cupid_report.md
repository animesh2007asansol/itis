# CUPID rules with a perfect record
1717 sessions, 2020-01-01 to 2026-12-11. Latest candle 2026-12-11.

## ALERT for 2026-12-14 (from the 2026-12-11 candle)
- No alert: no perfect-record rule fires on the latest candle.

## next_day_green (close>open) (next session)
- Outcome on a typical day: 42%
- Rules right every time: 3  |  expected by luck in earlier data: ~3
  - DOWN: lower_wick>=50% & higher_low & NOT above_5dma  right 16/16, luck 0.02%, avg +1.6%, worst -0.0%
  - DOWN: above_20dma & NOT body>=20% & NOT body<20%  right 13/13, luck 0.08%, avg +1.3%, worst -0.0%
  - DOWN: near_20d_high & NOT body>=20% & NOT body<20%  right 12/12, luck 0.14%, avg +1.4%, worst -0.0%

## next_day_close_up (next session)
- Outcome on a typical day: 51%
- Rules right every time: 1  |  expected by luck in earlier data: ~3
  - DOWN: close_top30% & gap_down<-0.5% & sweep_high  right 8/8, luck 0.33%, avg +2.4%, worst +0.1%

## close_up_in_5d (within 5 sessions)
- Outcome on a typical day: 54%
- Rules right every time: 0  |  expected by luck in earlier data: ~4

## close_up_in_20d (within 20 sessions)
- Outcome on a typical day: 58%
- Rules right every time: 7  |  expected by luck in earlier data: ~4
  - DOWN: NOT green & NOT red & NOT near_20d_high  right 14/14, luck 0.00%, avg +32.7%, worst +0.4%
  - DOWN: NOT green & NOT red & NOT up_5d  right 11/11, luck 0.01%, avg +32.8%, worst +2.2%
  - DOWN: NOT green & NOT red & NOT above_5dma  right 11/11, luck 0.01%, avg +24.1%, worst +0.4%
  - DOWN: NOT green & NOT red & NOT above_20dma  right 11/11, luck 0.01%, avg +41.1%, worst +2.2%
  - DOWN: gap_down<-0.5% & NOT green & NOT lower_wick>=10%  right 11/11, luck 0.01%, avg +41.2%, worst +2.5%

Not investment advice. Past patterns can fail.
