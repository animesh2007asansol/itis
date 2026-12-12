# CUPID rules with a perfect record
1677 sessions, 2020-01-01 to 2026-12-03. Latest candle 2026-12-03.

## ALERT for 2026-12-04 (from the 2026-12-03 candle)
- No alert: no perfect-record rule fires on the latest candle.

## next_day_green (close>open) (next session)
- Outcome on a typical day: 42%
- Rules right every time: 2  |  expected by luck in earlier data: ~8
  - DOWN: above_20dma & NOT body>=20% & NOT body<20%  right 13/13, luck 0.09%, avg +1.3%, worst -0.0%
  - DOWN: near_20d_high & NOT body>=20% & NOT body<20%  right 12/12, luck 0.15%, avg +1.4%, worst -0.0%

## next_day_close_up (next session)
- Outcome on a typical day: 51%
- Rules right every time: 1  |  expected by luck in earlier data: ~2
  - DOWN: close_top30% & gap_down<-0.5% & sweep_high  right 8/8, luck 0.34%, avg +2.4%, worst +0.1%

## close_up_in_5d (within 5 sessions)
- Outcome on a typical day: 53%
- Rules right every time: 0  |  expected by luck in earlier data: ~6

## close_up_in_20d (within 20 sessions)
- Outcome on a typical day: 57%
- Rules right every time: 7  |  expected by luck in earlier data: ~6
  - DOWN: NOT green & NOT red & NOT near_20d_high  right 14/14, luck 0.00%, avg +32.7%, worst +0.4%
  - DOWN: NOT green & NOT red & NOT up_5d  right 11/11, luck 0.01%, avg +32.8%, worst +2.2%
  - DOWN: NOT green & NOT red & NOT above_5dma  right 11/11, luck 0.01%, avg +24.1%, worst +0.4%
  - DOWN: NOT green & NOT red & NOT above_20dma  right 11/11, luck 0.01%, avg +41.1%, worst +2.2%
  - DOWN: gap_down<-0.5% & NOT green & NOT lower_wick>=10%  right 11/11, luck 0.01%, avg +41.2%, worst +2.5%

Not investment advice. Past patterns can fail.
