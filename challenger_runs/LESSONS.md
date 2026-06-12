# Lessons learned

Auto-appended verdicts + human feedback. The /improve-ecm skill reads this before every hypothesis.

## 000_champion (2026-06-11)
- change: baseline (re-implementation of production spec) [baseline]
- prime: **PROMOTE** — initial champion
- nearprime: **PROMOTE** — initial champion
- subprime: **PROMOTE** — initial champion

## 001_unrate_spline6 (2026-06-11)
- change: re-engineer unrate: level -> piecewise spline at knot 6.0 (below + above terms) [spline, driver=unrate]
- prime: **REJECT** — rmse 0.4467 >= champion 0.1213 on 29 common origins
- nearprime: **REJECT** — rmse 0.8311 >= champion 0.6545 on 29 common origins
- subprime: **REJECT** — rmse 1.0383 >= champion 1.0095 on 29 common origins

## 002_wrong_sign_test (2026-06-11)
- change: flip expected sign on unrate to "-" (gate test) [swap, driver=unrate]
- prime: **REJECT** — wrong sign — unrate: expected -, estimated +0.0884
- nearprime: **REJECT** — wrong sign — unrate: expected -, estimated +0.2734
- subprime: **REJECT** — wrong sign — unrate: expected -, estimated +0.5401

## 003_covid_dummy (2026-06-11)
- change: add event dummy covid_2020 (2020-03..2020-12) to short-run equation [dummy]
- prime: **REJECT** — rmse 0.1352 >= champion 0.1213 on 29 common origins
- nearprime: **REJECT** — rmse 0.7369 >= champion 0.6545 on 29 common origins
- subprime: **REJECT** — rmse 1.0255 >= champion 1.0095 on 29 common origins

## 004_unrate_ma6 (2026-06-11)
- change: re-engineer unrate: level -> 6-month moving average [ma, driver=unrate]
- prime: **REJECT** — rmse 0.2326 >= champion 0.1227 on 27 common origins
- nearprime: **REJECT** — rmse 0.8287 >= champion 0.6675 on 27 common origins
- subprime: **PROMOTE** — rmse 0.6096 < champion 1.0455 on 27 common origins (DM p=0.113)
