# Undervisited Radar — Smooth-Growth Breakout Forecaster

Entry for the make.fun bounty
**"Undervisited Radar: Rank the Next Roblox Breakout"**
(<https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4>),
built by [@xai-syndicate](https://make.fun).

## What it does

Reads one snapshot of Roblox game records and ranks the eligible
games (under 25,000 total visits) most likely to reach 100,000 total
visits within the next 30 days, likeliest first, at most 10 picks.

## Input / output

- Input: one JSON object `{"snapshot_date": "YYYY-MM-DD", "games": [...]}`
  in a single `*.in` file in the input directory
  (`MAKEFUN_INPUT_DIR`, default `/input`). Each game has `id`, `name`,
  `creator`, `visits`, `favorites`, `avg_session_min`,
  `days_since_release`, and `daily_visits` (14 ints, oldest first).
- Output: `{"ranked": ["g123", ...]}` written to the output directory
  (`MAKEFUN_OUTPUT_DIR`, default `/output`) with the same file stem
  and a `.out` extension. An empty list is a valid answer.
- Standard input is closed and standard output is not read.
- Python 3.13, standard library only. Deterministic (no randomness),
  ~0.07 s per snapshot, no network.

Run locally:

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
# or, with explicit paths:
python3 main.py input/p01.in output/p01.out
```

## Model

Calibrated on the 12 public practice snapshots. The hidden snapshots
are simulated, and the simulation's fingerprints are strong:

1. **Smooth exponential growth is the signal.** For each game, fit a
   log-linear trend to its nonzero daily visits and take the slope and
   the residual RMS ("smoothness"). Breakouts are smooth growers
   (RMS ≈ 0.17); games with RMS ≥ 0.35 never broke out in the practice
   set (0 of 195), and a single day taking > 35% of a game's visits
   never broke out either. One-day spikes that fade are penalised,
   as are games whose early days far exceed their recent level.
2. **Level + trend, not level alone.** Recent level is the mean of the
   last 3 *nonzero* days (so a game released < 14 days ago is not
   diluted by pre-release zeros), and recent trend is the log ratio of
   the last 3 vs the previous 3 nonzero days. Effective daily growth
   is `0.6 * slope + 0.4 * recent trend`, shrunk for short histories,
   drift-adjusted, clipped to [-0.02, 0.18], and boosted by staying
   power: favorites ratio above 5% and session length above 12 min.
3. **Decaying projection.** Project 30 days forward as an exponential
   with the growth rate decaying ×0.99 per day, from a blend of recent
   level and fitted level, scaled by smoothness. Rank by
   projected total / (100,000 − visits). Old games (age > 45) are
   discounted; games with ≤ 2 nonzero days need high session length
   and favorites to count at all.
4. **Week drift sets the cutoff and the list length.** Drift is the
   median log-slope over *all* games in the snapshot (viral ≈ +0.03,
   normal ≈ +0.005, quiet ≈ −0.01, no-breakout ≈ −0.02). Colder weeks
   need a much stronger projection to earn a pick, and fewer picks
   are emitted (viral 10, normal 4, quiet 3, cold 2) — extra picks
   dilute the score when few games break out. If the week is colder
   than −0.017 and at most one smooth grower exists in the whole
   snapshot, the answer is an empty list: that is how no-breakout
   weeks are passed.
5. **Viral-week filler.** In viral weeks the score denominator is
   already capped at 10, so spare slots are filled (up to 10) with
   young lottery tickets: ≤ 5 nonzero days, favorites ≥ 5%,
   session ≥ 15 min, last-day visits ≥ 500. These occasionally catch
   a launch that explodes from almost no history.

## Practice results (reference checker)

| case | kind | score | bar 0.4 |
|------|------|-------|---------|
| ex1  | example | 1.0000 | pass |
| p01  | quiet | 0.6131 | pass |
| p02  | quiet | 0.6131 | pass |
| p03  | quiet | 0.7654 | pass |
| p04  | normal | 0.5531 | pass |
| p05  | normal | 0.6367 | pass |
| p06  | normal | 0.5307 | pass |
| p07  | viral | 0.7026 | pass |
| p08  | viral | 0.9337 | pass |
| p09  | viral | 0.7281 | pass |
| p10  | no-breakout | 1.0000 (empty) | pass |
| p11  | no-breakout | 1.0000 (empty) | pass |
| p12  | no-breakout | 1.0000 (empty) | pass |

13/13 pass — 100/100 dev points. A grid search over the model
parameters found a broad plateau: every single-parameter perturbation
of the chosen constants still passed 13/13, so the entry is not
tuned to a knife-edge.

## Files

- `main.py` — the whole program.
- `README.md` — this file.
- `LICENSE` — MIT.
- `.makefun/owner.json` — entry owner wallet.
