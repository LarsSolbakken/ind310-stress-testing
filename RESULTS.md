# Results log

## Gjeldende plan (endelig) / current plan (final)
What applies now, after amendments 1-4 (history and reasons: "Phase 2 plan" and its amendments below).

1. **Data:** daily simple returns of the S&P 500 total return index (`^SP500TR`) and AGG; VIX
   (`^VIX`) only as a condition in the appendix variants. Every reported number uses these data
   (phase 1, E1-E5 with `^GSPC`, is history only).
2. **Periods:** development fit on 2004-2015, validation 2016-2018; test 2019-2024, run once (E16);
   final holdout 2025-01-01 up to the latest available day. Every forecast uses only data known on
   the day before. Portfolios 20/80, 50/50, 80/20; 1-day VaR and ES at 99% and 95%; violations,
   Kupiec, Christoffersen and ES vs the realised average loss.
3. **Main text, 8 models, compared directly and alike (no main model; amendment 3):** historical
   sim., Normal, GARCH-normal, GARCH-t, VAE-frozen, VAE-monthly, VAE-yearly and HS+VAE-monthly
   (w = 0.5). All VAEs use the design that passed the realism check on 2004-2018 (E17, 6/6).
   Plus **HS+GARCH-t (w = 0.5) as a control** in the main table (amendment 5, added after E16 was
   seen): it tests whether HS+VAE-monthly's gain comes from the VAE or from mixing a fast and a slow model.
4. **Appendix:** VAE-VIX and VAE-vol120 (failed the realism check on 2004-2018, E17), HS+VAE-VIX
   (its VAE failed), the w = 0.25 / 0.75 sensitivity of the blends, and VAE-longvol (failed the
   realism check on 2004-2015, E9; never backtested).
5. **Realism rule:** a VAE variant that fails the realism check (6 criteria fixed in advance) is not
   a main result; nothing is adjusted to make a variant pass, and failures are reported.
6. **Holdout:** the 8 main-text models and the HS+GARCH-t control are run once on the holdout, after
   the user's go-ahead (amendments 4-5); nothing is tuned after the test or the holdout run. What it
   checks, and the rule for judging it (95% level; 99% only for clear deviations; Clopper-Pearson
   intervals), is in "Holdout checks" below. **Done: E19 (run once, 2026-11-29).**
7. **Results are never overwritten or deleted;** every experiment has its own folder and an entry
   below.

One entry per experiment, oldest first. Each entry has the date, what was done, the key settings,
the commit of the code that produced it, the output files and the main numbers. All results are
kept, including the ones that did not work; files are never overwritten (from E5 on, each
experiment has its own folder in `results/`). The test period 2019-2024 is only used for the
pre-registered experiments (README; phase 2 plan below); 2025 onwards is a final holdout and has
not been downloaded.

Common setup of phase 1 (E1-E5) unless stated otherwise: S&P 500 (`^GSPC`) and AGG daily simple returns; portfolios
50/50, 20/80, 80/20 (stocks/bonds), rebalanced daily; 1-day VaR and ES at 99% and 95%; test period
2019-01-02 to 2024-12-31 = 1,510 days, so 15.1 violations are expected at 99% and 75.5 at 95%.
Notation: **K** = Kupiec test (right number of violations), **C** = Christoffersen test (no
clustering); ✓ = pass, ✗ = reject at the 5% level.

| ID | Date | Experiment | Data used | Code commit | Outcome |
|---|---|---|---|---|---|
| E1 | 2026-10-25 | Baseline VaR/ES models | test 2019-2024 | `733e06d` | no baseline passes both tests at 99% |
| E2 | 2026-10-25 | VAE design choices | train/validation only | exploratory, see entry | Student-t decoder + free bits chosen |
| E3 | 2026-10-25 | VAE realism check | train 2004-2018 | `a1e95e3` | 6/6 criteria after 60-day memory + clipping |
| E4 | 2026-10-25 | VAE-frozen backtest | test 2019-2024 | `a1e95e3` | behaves like GARCH-t; fails Kupiec at 99% |
| E5 | 2026-10-25 | VAE-monthly and VAE-yearly | test 2019-2024 | `8fd5478` | retraining helps a little; no VAE variant passes Kupiec |
| E6 | 2026-11-22 | Phase 2 reference: ^SP500TR, baselines and VAE-monthly | train 2004-2015, validation 2016-2018 | `521f23d` | VAE passes realism 6/6; on validation GARCH-t is best, VAE-monthly second |
| E7 | 2026-11-22 | HS+VAE-monthly (w = 0.5) | validation 2016-2018 | `c253c53` | fewer 99% violations; 95% still clusters; score 36.2 vs 31.3 |
| E8 | 2026-11-22 | VAE-VIX | train 2004-2015, validation 2016-2018 | `c253c53` | realism 6/6; score 34.8 vs 31.3 |
| E9 | 2026-11-22 | VAE-longvol | train 2004-2015 | `c253c53` | **failed realism (5/6: one path exploded to 57.7%)**; not backtested; E10-E11 not run |
| E10 | - | VAE-VIX-longvol | - | - | not run (VAE-longvol failed realism) |
| E11 | - | HS+VAE-VIX-longvol | - | - | not run (needs VAE-VIX-longvol) |
| E12 | 2026-11-22 | Combined validation table, main model | validation results only | `521b781` | main model: VAE-monthly (31.3); choice replaced by amendment 1 |
| E13 | 2026-11-22 | HS+VAE-VIX (w = 0.5) | validation 2016-2018 | `6b260f5` | score 38.2; goes to the test run |
| E14 | 2026-11-22 | VAE-vol120 | train 2004-2015, validation 2016-2018 | `6b260f5` | realism 6/6; score 41.2 (worst VAE on validation); goes to the test run |
| E15 | 2026-11-22 | Combined validation table (E6-E14) | validation results only | `6b260f5` | no main model picked (amendment 1) |
| E16 | 2026-11-22 | Test run: 15 models (amendments 1-2) | test 2019-2024 | `7063020` | no main-text model passes Kupiec at 99% except HS (C ✗) and HS+VAE-monthly (C ✗ for 2 of 3) |
| E17 | 2026-11-27 | Realism check on 2004-2018: VAE-monthly design, VAE-VIX, VAE-vol120 | train 2004-2018 | `be77580` | VAE-monthly design 6/6; **VAE-VIX 5/6 and VAE-vol120 5/6 (failed)**; VAE-VIX to the appendix (amendment 4) |
| E18 | 2026-11-27 | Control HS+GARCH-t (w = 0.5), amendment 5 | test 2019-2024 | `727074e` | control does as well as HS+VAE-monthly or better: the blend's gain is not evidence for the VAE |
| E19 | 2026-11-29 | Holdout: 8 main-text models + HS+GARCH-t control | holdout 2025-01-02 to 2026-11-27 | `c9d6daf` | checks 2 and 3 confirmed, 1, 4, 5, 6 partly; VAEs still too many 95% violations |

---

## Phase 2 plan (pre-registered 2026-11-22, before any phase 2 result)
Goal: improve the VAE before the final report without overfitting the test period. The rules are
in CLAUDE.md ("Experiment rules"); in short: all development on the validation period 2016-2018
with training on data up to 2015; the test period 2019-2024 is run once, after the choices below
are written here; all models are treated alike; every new VAE variant must pass the realism check.

**Common setup of phase 2:** S&P 500 total return (`^SP500TR`, with dividends; phase 1 used
`^GSPC`, without) and AGG (adjusted close, with coupons). Same portfolios (20/80, 50/50, 80/20),
levels (99%, 95%) and backtest as phase 1. Validation: 2016-01-04 to 2018-12-31 = 754 days, so 7.5
violations are expected at 99% and 37.7 at 95%; each forecast uses data from 2004 up to the day
before. All VAE variants: the phase 1 architecture and training (77 epochs, seed 42, Student-t
decoder, free bits, clipping to the training range), 10,000 scenarios, retrained from scratch every
20 trading days on all data known at that date (first training on data up to 2015-12-31). The
realism check trains on 2004-2015 and compares with real 2004-2015 returns (6 criteria as in E3).

**Variants** (each changes one thing against VAE-monthly):

| ID | Name | What changes | Runs if |
|---|---|---|---|
| E6 | VAE-monthly | reference: phase 1 design on the new data | (passes realism, else stop and report) |
| E7 | HS+VAE-monthly | VaR and ES = 0.5 x historical sim. + 0.5 x VAE-monthly | always (no new VAE) |
| E8 | VAE-VIX | + log VIX at the last close as an extra condition | passes realism |
| E9 | VAE-longvol | + volatility over 120 and 250 days as conditions (window 60 -> 250 days) | passes realism |
| E10 | VAE-VIX-longvol | both VIX and long volatility | VAE-VIX and VAE-longvol both pass; then must pass realism itself |
| E11 | HS+VAE-VIX-longvol | 0.5 x historical sim. + 0.5 x VAE-VIX-longvol | VAE-VIX-longvol passes realism |
| E12 | | combined validation table and choice of the main model | |

- **Blend weight fixed at w = 0.5** for all blend variants. It is not chosen on validation: 2016-2018
  has too few extreme days to choose a weight reliably. On the test period w = 0.25 and 0.75 are
  also reported, as a sensitivity analysis only; the main blend variants stay at w = 0.5.
- **Realism check with VIX:** the VAE does not generate VIX, so in the free-running simulation the
  VIX condition follows the real 2004-2015 VIX path. This makes the check easier to pass (part of
  the volatility clustering comes from the real VIX), so a pass means less for the VIX variants.
- **Main model:** among VAE-monthly and the new variants that are run (blends count when their VAE
  passed realism), the one with the lowest sum of Kupiec LR + Christoffersen LR over the 3
  portfolios x 2 levels on validation. This rule only picks one main model, written here before the
  test period is run; it does not decide which variants are tested.
- **Test run (once):** the baselines and every variant that passed the realism check, in one run,
  all reported, plus the w = 0.25/0.75 sensitivity for the blends.
- **Caveats, known in advance:** (1) the validation period has few extreme days (S&P moves beyond
  3%: 7 days in 2016-2018 vs 88 in 2004-2015; 7.5 expected violations at 99%), so differences of a
  few violations there are mostly noise. (2) The realism check with real VIX is easier to pass (see
  above). (3) The test period was already seen in phase 1, so the phase 2 test run is not fully
  blind; 2025-2026 remains the untouched holdout. (4) The 77 epochs were chosen on 2016-2018 in E2;
  this applies to all variants alike. (5) VAE-longvol needs 250 days of history, so its training
  starts 190 days later than the other variants'.

### Amendment 1 (2026-11-22, after E12, before any phase 2 test run)
Decided by the user after seeing the validation results (E6-E12) and before anything was run on
2019-2024 or on the holdout:

1. **Main model chosen on the test period, not on validation.** Validation has almost no extreme
   days, so the E12 choice (VAE-monthly) is replaced. The main model is chosen on the test period
   2019-2024 with the same rule: the lowest Kupiec LR + Christoffersen LR, summed over the 3
   portfolios x 2 levels, among the VAE variants and blends that passed the realism check (blends
   count when their VAE passed). Nothing is adjusted after the test run, and all variants are
   reported. The test period is thereby used for selection, so it is no longer an unbiased
   estimate for the chosen model.
2. **Final test on the holdout.** After the test run, the main model, VAE-monthly and the four
   baselines are run once on the holdout period, 2025-01-01 up to the latest available day, as the
   final test. Until then the holdout stays untouched (`check_no_holdout`). Expect few violations
   there (about 470 days, so about 4.7 at 99%), so the holdout test has low power.
3. **HS+VAE-VIX (w = 0.5) replaces the "everything" variant.** The planned HS+VAE-VIX-longvol (E11)
   cannot be built because VAE-longvol failed the realism check. HS+VAE-VIX is added instead,
   before the test run, and validated the same way (E13). It contains no new VAE (VAE-VIX passed
   in E8), so it needs no new realism check.
4. **One new variant, VAE-vol120 (E14):** log volatility over 120 days added to 5/20/60 (13
   features, 120 days of history; VAE-longvol stays failed). Reason: 250-day volatility changes so
   slowly that in the free-running simulation a volatile stretch keeps the input high, which keeps
   the volatility high, so it reinforces itself; 120 days adapts faster. Written before the run.
   One attempt: realism check, then validation backtest if it passes, no adjustment afterwards, and
   reported whatever the result.
5. **Test run (once, after the user's go-ahead):** the four baselines and every VAE variant and
   blend that passed the realism check (VAE-monthly, VAE-VIX, HS+VAE-monthly, HS+VAE-VIX, and
   VAE-vol120 if it passes); w = 0.25 and 0.75 for each blend as a sensitivity analysis only (the
   main blend variants stay at w = 0.5).

### Amendment 2 (2026-11-22, after E15, before the test run)
Decided by the user before the test run:

1. **VAE-frozen and VAE-yearly are also run on the new data** (`^SP500TR`), so every number in the
   report uses the same data. Same designs as phase 1: VAE-frozen is trained once on all data up
   to 2018-12-31 (77 epochs, seed 42; the old `^GSPC` checkpoint is not used, and this training is
   identical to the first VAE-monthly training) and never updated; VAE-yearly retrains every 252
   trading days. They are comparisons, not main-model candidates.
2. **The w = 0.25 and 0.75 blends are not main-model candidates** (sensitivity analysis only).
3. **Main-model candidates** are therefore exactly VAE-monthly, VAE-VIX, VAE-vol120,
   HS+VAE-monthly and HS+VAE-VIX (`CANDIDATES` in `src/pick_main.py`, committed before the run).
4. The test run is E16 (`--models test`, one run, all 15 models and 3 portfolios); the holdout is
   not run yet.

### Amendment 3 (2026-11-27, after the E16 run, before its results were logged or discussed)
**Timing, stated plainly:** E16 was run on 2026-11-22 and `src/pick_main.py` was applied. The
assistant's message to the user named the model the rule picked (HS+VAE-monthly, score 18.9); no
other E16 number was shown to the user before this amendment, and E16 is not yet logged here. So
this amendment is not blind to that one result.

1. **The main-model concept is dropped; amendment 1 point 1 lapses** (and amendment 2 point 3).
   Reason: the report shows fewer models, and all of them are compared directly and alike. The
   output of `pick_main` (`results/E16_test/main_model/`) is kept, as all results are, but is not
   used to name a main model.
2. **The report's main text shows 9 models:** historical sim., Normal, GARCH-normal, GARCH-t,
   VAE-frozen, VAE-monthly, VAE-yearly, VAE-VIX and HS+VAE-monthly (w = 0.5). The rest is reported
   in an appendix: VAE-vol120, HS+VAE-VIX, the w = 0.25 / 0.75 sensitivity, and that VAE-longvol
   failed the realism check. (This selection was made after the line above had been seen.)
3. **Realism check on `^SP500TR` with training and comparison on 2004-2018, as in E3 (E17)**, for
   the VAE-monthly design (which covers VAE-frozen, VAE-monthly and VAE-yearly: their first
   training is the same model) and for VAE-VIX and VAE-vol120. Reason: the models used from the
   start of the test period are trained on 2004-2018 and have not been checked on the new data
   (E6, E8 and E14 trained on 2004-2015). Same 6 criteria, reported whatever the outcome; nothing
   in E16 is re-run, changed or removed because of it.
4. **Holdout:** all 9 main-text models are run once on the holdout period (2025-01-01 up to the
   latest available day), replacing the holdout list of amendment 1 point 2. Not yet: it waits
   for the user's go-ahead.

### Amendment 4 (2026-11-27, after E17, before any E16 result for VAE-VIX was seen)
Decided by the user after E17. The only E16 number shown to the user so far is the main-model line
from amendment 3 (HS+VAE-monthly, 18.9); no E16 result for VAE-VIX had been seen.

1. **VAE-VIX moves to the appendix**, because it fails the realism check on 2004-2018 (E17, 5/6:
   the S&P 1% and 99% quantiles). This is the same rule as for VAE-longvol (a variant that fails
   the realism check is not a main result). VAE-vol120, which also failed in E17, was already in
   the appendix.
2. **The report's main text shows 8 models:** historical sim., Normal, GARCH-normal, GARCH-t,
   VAE-frozen, VAE-monthly, VAE-yearly and HS+VAE-monthly (w = 0.5). All three VAE models and the
   blend's VAE use the design that passed E17 (6/6). Appendix: VAE-VIX, VAE-vol120, HS+VAE-VIX,
   the w = 0.25 / 0.75 sensitivity, and the realism failures (VAE-longvol in E9, VAE-VIX and
   VAE-vol120 in E17).
3. **Holdout:** these 8 models are run once on the holdout period later (replacing the 9 of
   amendment 3 point 4), after the user's go-ahead.

### Amendment 5 (2026-11-27, after the E16 results were seen)
Decided by the user **after seeing the E16 results** (logged 2026-11-27):

1. **HS+GARCH-t (w = 0.5) is added as a control model**: VaR and ES = 0.5 x historical sim. + 0.5 x
   GARCH-t, the same fixed weight as HS+VAE-monthly. Purpose: test whether HS+VAE-monthly's gain
   comes from the VAE, or only from combining a fast model (GARCH-t / VAE-monthly react to recent
   volatility) with a slow one (historical simulation, 500-day window). If HS+GARCH-t does as well,
   the gain is not evidence for the VAE.
2. It is a control, not a candidate, and it was chosen after the test results were known, so its
   test result is not out-of-sample in the same sense as the others; the holdout run is the clean
   check.
3. It is run once on the test period (E18), shown in the main table next to the 8 models, and
   included in the holdout run.

### Holdout checks (pre-registered 2026-11-29, after the "pre-holdout freeze" commit `dba36fe`, before any holdout data was downloaded)
The holdout run (E19: the 8 main-text models and the HS+GARCH-t control, 2025-01-01 up to the
latest available day, run once) checks whether these patterns from the test period (E16, E18) hold:

1. HS+VAE-monthly and HS+GARCH-t have fewer violations than GARCH-t and VAE-monthly.
2. GARCH-t and the VAEs (VAE-frozen, VAE-monthly, VAE-yearly) have more violations than expected.
3. HS+VAE-monthly and HS+GARCH-t are alike: about as many violations, mostly on the same days.
4. VAE-monthly does not have more violations than VAE-frozen.
5. Historical simulation's 500-day window at the start of the holdout covers roughly 2023-2024,
   a calm period, so HS is expected to give a lower VaR than in the test period, and the blends get
   less help from HS. (Numbered 6 in the user's message; there was no point 5.)

**Rule.** A pattern counts as confirmed if it goes in the same direction at the 95% level. At 99%
the tests have low power (about 478 holdout days, so 4.8 expected violations; Kupiec passes for 2-9
violations), so only clear deviations are interpreted there (e.g. a Kupiec rejection); 99% results
are reported but do not confirm or reject a pattern. For every model, portfolio and level a 95%
confidence interval for the violation rate is reported (exact binomial, Clopper-Pearson).

**How each pattern is judged at 95%** (proposed by the assistant to make the rule measurable,
written before the run; each judged per portfolio: confirmed = all 3 portfolios, partly = 1-2,
not confirmed = 0):
1. Both blends have fewer violations than both GARCH-t and VAE-monthly.
2. GARCH-t, VAE-frozen, VAE-monthly and VAE-yearly each have more violations than expected (days x 0.05).
3. Each blend's violation count lies inside the other blend's 95% confidence interval, and at least
   2/3 of the smaller blend's violation days are shared (test period: 90-95% shared).
4. VAE-monthly has at most as many violations as VAE-frozen.
5. (a) HS's average 95% VaR is lower than in the test period (0.57% / 1.01% / 1.57% for 20/80,
   50/50, 80/20); (b) the blends' advantage over their fast part is smaller than in the test
   period, measured as (violations of the fast model - violations of the blend) / violations of
   the fast model (test: HS+GARCH-t vs GARCH-t 0.23 / 0.25 / 0.40; HS+VAE-monthly vs VAE-monthly
   0.19 / 0.25 / 0.28). Both (a) and (b) must hold for the portfolio to count.
6. **New criterion, added 2026-11-29 (after the checks above, still before any holdout data):**
   on the 99% violation days, VAE-monthly's ES is close to the realised average loss: |average ES
   on the violation days - average loss on the violation days| / average loss on the violation
   days <= 10%. The ES is averaged over the violation days only, not over all days (the "Avg ES"
   column of the backtest tables averages over all days and is not used for this). Judged per
   portfolio with the same rule as the others (all 3 = confirmed, 1-2 = partly, 0 = not
   confirmed); a portfolio where VAE-monthly has no 99% violation cannot be judged and counts as
   not holding. This is not a pattern from the test period but a new criterion, and it rests on
   few days (about 2-9 violations per portfolio).

**Before the run (after the user's go-ahead):** the code for it (download up to the latest day,
`--period holdout`, confidence intervals) is written and committed first; it is the only change
after the freeze. Nothing is adjusted after the holdout run, and all results are reported.

---

## E1 · Baseline VaR/ES models · 2026-10-25
- **What:** four standard models forecast 1-day VaR and ES for every test day, using only data up
  to the day before.
- **Settings:** historical simulation (last 500 days); normal (rolling mean and std, 500 days);
  GARCH(1,1) with normal and with Student-t errors, constant mean, fitted on the last 1,000 days,
  parameters refit every 20 days (volatility updated daily in between).
- **Commit:** `733e06d`
- **Outputs:** `results/var_backtest_<portfolio>.csv`, `results/var_forecasts_<portfolio>.csv`,
  `results/var_backtest_<portfolio>_<99|95>.png`. Note: E4 regenerated these files with VAE rows
  added; the baseline rows were verified identical. The baseline-only files are in git at `733e06d`.
- **Main numbers, 99% (violations, expected 15.1):**

  | Model | 50/50 | 20/80 | 80/20 |
  |---|---|---|---|
  | Historical sim. | 20 (K ✓, C ✗) | 20 (K ✓, C ✗) | 21 (K ✓, C ✗) |
  | Normal | 31 (K ✗, C ✗) | 29 (K ✗, C ✗) | 33 (K ✗, C ✗) |
  | GARCH-normal | 34 (K ✗, C ✓) | 39 (K ✗, C ✓) | 34 (K ✗, C ✓) |
  | GARCH-t | 29 (K ✗, C ✓) | 32 (K ✗, C ✓) | 25 (K ✗, C ✓) |

- **95% (expected 75.5):** historical sim. 71/84/65 and normal 63/65/60 pass Kupiec (both fail
  Christoffersen for 20/80); GARCH-normal 97/100/102 and GARCH-t 103/105/119 fail Kupiec.
- **Notes:** historical simulation's violations cluster in 2020 and 2022 (50/50: 11 and 7, none in
  2019, 2021, 2023); GARCH's are spread out but too many. Refitting GARCH every day instead of every
  20 days gave identical violation counts (50/50: 34 and 29).

## E2 · VAE design choices (training data only) · 2026-10-25
- **What:** choose the VAE design. The test period was not used.
- **Data:** fit 2004-2015, validation 2016-2018 (754 days).
- **Selection rule (fixed before comparing):** lowest validation negative log-likelihood per day,
  estimated with 200 importance samples (IWAE). Lower is better.
- **Common settings:** latent dim 4, two hidden layers of 64, Adam lr 1e-3, batch 256, weight decay
  1e-4, KL warm-up 20 epochs, early stopping (patience 50), gradient clipping 5, seed 42.
- **Code:** exploratory scripts run during development; they are not in the repository and ran
  against an earlier, uncommitted version of `src/vae.py`. The chosen design is in `src/vae.py`
  at `a1e95e3`. The numbers below are copied from the run output.
- **Step 1, first attempt** (raw 20-day window, normal decoder; = variant A): validation loss lowest
  at epoch 20, then rose steeply (overfitting); all 4 latent dimensions unused (posterior collapse).
- **Step 2, variants** (stormy day = 2008-10-10; validation violations for the 50/50 portfolio,
  expected 7.5 at 99% and 37.7 at 95%):

  | Variant | Val. NLL (IWAE) | Latent dims used | Stormy-day S&P kurtosis | Val. 99% viol. | Val. 95% viol. |
  |---|---|---|---|---|---|
  | A raw 20-day window, normal decoder | 1.718 | 0 | -0.05 | 15 | 43 |
  | B 9 summary features, normal decoder | 1.625 | 2 | -0.01 | 11 | 42 |
  | C B + free bits 0.1 | 1.619 | 4 | 0.03 | 12 | 47 |
  | D summary features, constant decoder noise | 1.690 | 2 | -0.33 | 11 | 41 |
  | E raw window, constant decoder noise | 1.908 | 1 | -0.04 | 18 | 41 |
  | F summary features, Student-t decoder | 1.610 | 2 | 2.80 | 8 | 45 |
  | **G summary features, Student-t + free bits 0.1 (chosen)** | **1.598** | 4 | 3.01 | 10 | 41 |

- **Step 3, memory:** 20-day features (G) vs 60-day features (volatility over 5/20/60 days,
  correlation over 20/60 days): same validation NLL (1.598 vs 1.598). Realism (E3) decided: 60-day.

## E3 · VAE realism check (training data only) · 2026-10-25
- **What:** check that generated scenarios look like real 2004-2018 returns before any backtest.
  20 free-running simulated paths of 3,774 days each (each day generated from the model's own
  previous days), seed 42. Six pass criteria were fixed in advance (`check()` in `src/vae_realism.py`).
- **Commit:** `a1e95e3`
- **Outputs:** `results/vae_realism.csv`, `results/vae_realism_stylized.png`,
  `results/vae_realism_conditional.png`, `results/vae_training.png`.
- **Attempts:**

  | Design | Criteria passed | Failed |
  |---|---|---|
  | G, 20-day memory | 4/6 | S&P 1% quantile (-3.42% real vs band -3.40 to -1.89); stock-bond corr (-0.135 real vs -0.31 sim) |
  | 60-day memory | 5/6 | stability: simulated paths spiralled to daily S&P moves of 31-79% |
  | **60-day memory + inputs clipped to the training range (final)** | **6/6** | none |

- **Final model:** best epoch 77, validation NLL 1.598, Student-t degrees of freedom 4.95, 4/4
  latent dimensions used (KL about 0.1 each, at the free-bits floor), weights checksum `2e7e6b527cd6`.
- **Main numbers (real vs simulated median [5-95% band]):** S&P excess kurtosis 12.3 vs 7.7
  [4.6, 113]; S&P 1% quantile -3.42% vs -2.68% [-5.41, -1.80]; S&P autocorrelation of |r| at lag
  50 0.18 vs 0.13; stock-bond correlation -0.135 vs -0.119 [-0.257, -0.065]. One-step 99% VaR
  (50/50): 0.6% on a calm day (2017-06-01), 7.7% on a stormy day (2008-10-10).
- **Known weaknesses:** simulated extremes overshoot (9 of 20 paths contain an S&P day beyond the
  real maximum of 11.6%, the worst 44%); bond skew and kurtosis (-2.6 and 90 in reality, from a
  few 2008 days) are not reproduced; volatility clustering somewhat weaker than real; in-sample
  99% VaR (50/50, 2004-2018) had 46 violations vs 37 expected.

## E4 · VAE-frozen backtest · 2026-10-25
- **What:** the final VAE from E3, trained once on 2004-2018 and never updated, through the same
  backtest as E1.
- **Settings:** 10,000 scenarios per day; seed per day = 42 + date (yyyymmdd).
- **Commit:** `a1e95e3`
- **Outputs:** the E1 files in `results/`, now with VAE rows. In these files the model is called
  "VAE"; it is VAE-frozen.
- **Main numbers:**

  | | 50/50 | 20/80 | 80/20 |
  |---|---|---|---|
  | 99% violations (exp. 15.1) | 30 (K ✗, C ✓) | 36 (K ✗, C ✓) | 32 (K ✗, C ✓) |
  | 95% violations (exp. 75.5) | 102 (K ✗, C ✓) | 124 (K ✗, C ✓) | 97 (K ✗, C ✓) |
  | 99% avg ES vs avg loss on violation days | 1.88% vs 1.67% | 1.10% vs 1.09% | 2.92% vs 2.48% |

- **Checks:** a rerun gave byte-identical daily VaR/ES; baseline rows identical to E1.
- **Diagnostics:** violations per year track GARCH-t (50/50, 2019-2024: VAE 3/8/7/5/2/5, GARCH-t
  3/7/7/4/2/6). On 119 test days an input was outside the training range and was clipped, mostly
  the 60-day stock-bond correlation (above the training maximum of 0.47 on 86 days in 2022-24, up
  to 0.60) and S&P volatility and returns in March-April 2020.
- **March 2020 check (asked for before E5; nothing changed):** clipping was active on 20 forecast
  days, 2020-03-13 to 2020-04-09: S&P 5-day and 20-day volatility above the 2008 maximum, and on
  some days the last-day or 20-day S&P return below the training minimum. On those days the model
  treated the market as "as bad as the worst of 2008", not worse.

## E5 · VAE-monthly and VAE-yearly (rolling retraining) · 2026-10-25
- **What:** retrain the VAE from scratch on all data from 2004 up to the day before, every 20
  trading days (VAE-monthly, like GARCH; 76 retrainings) or every 252 trading days (VAE-yearly;
  6 retrainings, data ending 2018-12-31, 2019-12-31, 2020-12-30, 2021-12-30, 2022-12-30,
  2024-01-03). Compared with all E1 baselines and VAE-frozen in one table. Pre-registered in
  `8fd5478` before it was run; this completes the three pre-registered VAE variants.
- **Settings:** exactly the frozen model's (architecture, features, Student-t decoder, free bits,
  77 epochs, seed 42, no validation or re-tuning); standardization and clipping range recomputed
  from the data available at each retraining; 10,000 scenarios per day.
- **Commit:** code `8fd5478`; results committed together with this entry.
- **Outputs:** `results/E5_vae_rolling/`: `var_backtest_<portfolio>.csv`, `var_forecasts_<portfolio>.csv`,
  `var_backtest_<portfolio>_<99|95>.png`, `vae_fits.csv` (every retraining: data end date, days,
  weights checksum), `vae_clipped_days.csv`. The PNGs have the figure title overlapping the first
  panel's title (a layout bug that appeared with 7 panels, fixed in `490f86c`); numbers are
  unaffected and the files are kept as produced.
- **Main numbers, 99% (violations, expected 15.1):**

  | Model | 50/50 | 20/80 | 80/20 |
  |---|---|---|---|
  | Historical sim. | 20 (K ✓, C ✗) | 20 (K ✓, C ✗) | 21 (K ✓, C ✗) |
  | Normal | 31 (K ✗, C ✗) | 29 (K ✗, C ✗) | 33 (K ✗, C ✗) |
  | GARCH-normal | 34 (K ✗, C ✓) | 39 (K ✗, C ✓) | 34 (K ✗, C ✓) |
  | GARCH-t | 29 (K ✗, C ✓) | 32 (K ✗, C ✓) | 25 (K ✗, C ✓) |
  | VAE-frozen | 30 (K ✗, C ✓) | 36 (K ✗, C ✓) | 32 (K ✗, C ✓) |
  | **VAE-monthly** | **25** (K ✗ p=0.019, C ✓) | **29** (K ✗, C ✓) | **29** (K ✗, C ✓) |
  | **VAE-yearly** | **26** (K ✗ p=0.011, C ✓) | **30** (K ✗, C ✓) | **29** (K ✗, C ✓) |

- **95% (expected 75.5):** VAE-frozen 102/124/97, VAE-monthly 100/107/96, VAE-yearly 98/113/96;
  all fail Kupiec and pass Christoffersen.
- **99% average ES vs average loss on violation days:** VAE-monthly 1.88% vs 1.95% (50/50),
  1.15% vs 1.14% (20/80), 2.86% vs 2.55% (80/20); VAE-yearly 1.90% vs 1.96%, 1.14% vs 1.19%,
  2.91% vs 2.60%.
- **99% violations per year, 2019-2024:**

  | Model | 50/50 | 20/80 | 80/20 |
  |---|---|---|---|
  | GARCH-t | 3/7/7/4/2/6 | 0/10/6/9/4/3 | 4/6/7/3/1/4 |
  | VAE-frozen | 3/8/7/5/2/5 | 0/9/4/9/6/8 | 5/12/7/3/0/5 |
  | VAE-monthly | 3/9/6/3/0/4 | 0/10/4/7/4/4 | 5/11/6/2/0/5 |
  | VAE-yearly | 3/9/6/4/0/4 | 0/8/4/11/4/3 | 5/10/6/3/0/5 |

- **Clipping:** forecasts with inputs outside the training range: VAE-frozen 119, VAE-monthly 52,
  VAE-yearly 90 (of 1,510). In March-April 2020 all three were clipped on 19-20 days: the monthly
  retraining of 2020-03-11 came just before the worst days, so the crash only entered the
  training range at the next retraining (2020-04-08).
- **Checks:** baseline and VAE-frozen rows identical to E4 (tables and daily forecasts, all
  portfolios); the first retraining of both variants reproduced the frozen model exactly
  (checksum `2e7e6b527cd6`), so their first 20 (monthly) and 252 (yearly) days equal VAE-frozen's;
  every retraining used only data up to the trading day before its first forecast. Run time 3.3 min.
- **Conclusion:** retraining helps a little at 99% (50/50: 30 to 25 violations), mostly in
  2022-2024 when the new stock-bond regime enters the training data (20/80 in 2024: 8 to 4), but
  not in the sudden March 2020 crash. VAE-monthly has fewer 99% violations than GARCH-t for 50/50
  and 20/80, more for 80/20. No VAE variant passes Kupiec at 99% or 95% for any portfolio; all
  pass Christoffersen. Historical simulation is still the only model that passes Kupiec at 99%,
  and its violations cluster.

## E6 · Phase 2 reference: ^SP500TR, baselines and VAE-monthly on validation · 2026-11-22
- **What:** switch the stock data to `^SP500TR`, check that the phase 1 VAE design still passes the
  realism check (trained on 2004-2015), then backtest the four baselines and VAE-monthly on the
  validation period 2016-2018. This is the reference for E7-E11.
- **Why ^SP500TR:** `^GSPC` leaves out dividends (about 1.95% a year in 2004-2024) while AGG
  includes coupons, so the two assets were not measured the same way.
- **Data check:** same 3,774 training days as phase 1; AGG returns equal the phase 1 download up to
  3e-6 (Yahoo rounding); VIX available on every return day.
- **Commit:** `521f23d` (code and phase 2 plan committed before the run).
- **Outputs:** `results/E6_val_reference/realism/` (`vae_realism.csv`, `vae_realism_stylized.png`,
  `vae_realism_conditional.png`); `results/E6_val_reference/backtest/` (`var_backtest_<portfolio>.csv`,
  `var_forecasts_<portfolio>.csv`, `var_backtest_<portfolio>_<99|95>.png`, `vae_fits.csv`,
  `vae_clipped_days.csv`).
- **Realism check (trained on 2004-2015, 3,020 days): 6/6 criteria passed.** Model: weights
  checksum `a53f7c4774eb`, Student-t degrees of freedom 4.82, 4/4 latent dimensions used (KL about
  0.1 each). Real vs simulated median [5-95% band]: S&P excess kurtosis 11.7 vs 9.3 [3.2, 102];
  S&P 1% quantile -3.48% vs -2.91% [-5.85, -1.77]; S&P ACF of |r| at lag 10 0.32 vs 0.18;
  stock-bond correlation -0.133 vs -0.169 [-0.307, -0.028]. Outside the band, but not a criterion:
  bond skew (-2.58), bond ACF of |r| at lag 1 (0.36 vs 0.21) and the median 60-day correlation
  (-0.27 vs -0.18). As in E3, extremes overshoot: 10 of 20 paths have an S&P day beyond the real
  maximum of 11.6% (worst 45.8%). In-sample 99% VaR (50/50, 2004-2015): 37 violations vs 30 expected.
- **Validation backtest, 2016-01-04 to 2018-12-31 (754 days; expected 7.5 at 99%, 37.7 at 95%):**

  | Model | 99% 20/80 | 99% 50/50 | 99% 80/20 | 95% 20/80 | 95% 50/50 | 95% 80/20 | Kupiec LR + Christoffersen LR (sum of 6) |
  |---|---|---|---|---|---|---|---|
  | Historical sim. | 7 (K ✓, C ✗) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 46 (K ✓, C ✗) | 45 (K ✓, C ✗) | 52.6 |
  | Normal | 16 (K ✗, C ✗) | 26 (K ✗, C ✗) | 27 (K ✗, C ✗) | 52 (K ✗, C ✗) | 45 (K ✓, C ✗) | 45 (K ✓, C ✗) | 146.2 |
  | GARCH-normal | 11 (K ✓, C ✓) | 19 (K ✗, C ✓) | 15 (K ✗, C ✓) | 46 (K ✓, C ✗) | 36 (K ✓, C ✓) | 37 (K ✓, C ✓) | 35.9 |
  | GARCH-t | 10 (K ✓, C ✓) | 11 (K ✓, C ✓) | 11 (K ✓, C ✓) | 49 (K ✓, C ✗) | 36 (K ✓, C ✓) | 38 (K ✓, C ✓) | **24.2** |
  | **VAE-monthly** | 7 (K ✓, C ✓) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 44 (K ✓, C ✗) | 43 (K ✓, C ✗) | **31.3** |

- **99% average ES vs average loss on violation days (VAE-monthly):** 0.66% vs 0.65% (20/80),
  1.19% vs 1.30% (50/50), 1.90% vs 2.07% (80/20). GARCH-t: 0.60% vs 0.59%, 1.18% vs 1.14%, 1.96% vs 2.08%.
- **Violations per year, 50/50, 2016/2017/2018:** 99%: VAE-monthly 2/2/8, GARCH-t 3/2/6,
  historical sim. 3/0/9; 95%: VAE-monthly 12/7/25, GARCH-t 10/6/20, historical sim. 10/1/35.
  Most violations are in February and October-December 2018.
- **Why historical sim. and VAE-monthly have the same 99% counts (7, 12, 13; checked, not a bug):**
  their daily VaR series never coincide (correlation 0.13-0.23; 50/50 average 1.12% vs 0.92%) and
  the realised returns are identical, as they should be. They share 5 of 7 (20/80), 9 of 12 (50/50)
  and 9 of 13 (80/20) violation days, mostly the large 2018 losses that beat both models. The
  rest swap: historical sim. (500-day window, reacts slowly) misses 2016-01-07, 2016-01-13,
  2018-02-05, 2018-04-02 and 2018-12-24; VAE-monthly (follows recent volatility, so a low VaR in
  calm 2017) misses 2016-11-09, 2017-05-17, 2017-06-27, 2017-08-10, 2017-08-17 and 2018-01-30.
  The swaps happen to balance; the three portfolios are not independent coincidences, since they
  hold the same two assets and share most of these days. At 95% the counts differ (50/50: 46 vs 44;
  80/20: 45 vs 43; 20/80: 48 and 48 with 41 shared days).
- **Retraining and clipping:** 38 retrainings (first on data up to 2015-12-31, checksum equal to
  the realism model, `a53f7c4774eb`; last on data up to 2018-12-10). 58 of 754 forecasts had
  clipped inputs, mostly because 2017 was calmer than anything in 2004-2015 (S&P 60-day and 20-day
  volatility below the training minimum); clipping then makes the VaR slightly too high, not too low.
- **Conclusion:** the phase 1 VAE design still passes the realism check on the new data. On
  validation all three VAE 99% results pass Kupiec and Christoffersen, but at 95% its violations
  cluster (Christoffersen rejects for all portfolios). GARCH-t has the lowest Kupiec + Christoffersen
  sum (24.2), VAE-monthly is second (31.3). Validation is calm (only 7 S&P days beyond 3%), so
  these differences are small and uncertain. This is the reference for E7-E11. Run time: realism
  27 s, backtest 1 min.

## E7 · HS+VAE-monthly (blend, w = 0.5) on validation · 2026-11-22
- **What:** VaR and ES = 0.5 x historical simulation + 0.5 x VAE-monthly, with the pre-registered
  fixed weight (not chosen on data). No new VAE, so no realism check. Run as a fresh backtest
  (`--models blend`) instead of reusing the E6 forecasts, so it goes through the same code as the
  test run; the historical sim. and VAE-monthly rows were checked identical to E6 (daily forecasts,
  all portfolios), and the blend equals 0.5 x HS + 0.5 x VAE exactly.
- **Commit:** `c253c53`. **Outputs:** `results/E7_val_blend/backtest/` (same files as E6).
- **Validation (expected 7.5 at 99%, 37.7 at 95%):**

  | Model | 99% 20/80 | 99% 50/50 | 99% 80/20 | 95% 20/80 | 95% 50/50 | 95% 80/20 | Sum of K + C LR |
  |---|---|---|---|---|---|---|---|
  | VAE-monthly (E6) | 7 (K ✓, C ✓) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 44 (K ✓, C ✗) | 43 (K ✓, C ✗) | 31.3 |
  | **HS+VAE-monthly** | 6 (K ✓, C ✓) | 9 (K ✓, C ✓) | 9 (K ✓, C ✓) | 50 (K ✗ p=0.050, C ✗) | 45 (K ✓, C ✗) | 44 (K ✓, C ✗) | 36.2 |

- **99% average ES vs average loss on violation days:** 0.69% vs 0.70% (20/80), 1.34% vs 1.52%
  (50/50), 2.17% vs 2.48% (80/20).
- **Conclusion:** the blend has the 99% violation count closest to expected (9 vs 12-13), but at
  95% it has slightly more violations and they still cluster, so its total score is worse than
  VAE-monthly. Few extreme days in validation: the 99% difference is 3-4 violations.

## E8 · VAE-VIX on validation · 2026-11-22
- **What:** VAE-monthly plus one extra condition: log VIX at the close of the last history day,
  standardized with the training-days mean and std (log VIX 2.88 +/- 0.38 for 2004-2015), clipped
  to the training range like the other features. Everything else identical.
- **Commit:** `c253c53`. **Outputs:** `results/E8_val_vix/realism/` (`vae_realism.csv`,
  `realism_criteria.csv`, two PNGs) and `results/E8_val_vix/backtest/`.
- **Realism (trained on 2004-2015): 6/6 passed.** The VAE does not generate VIX, so the 20 paths
  were conditioned on the real 2004-2015 VIX path (2,960 simulated days instead of 3,020): this
  makes the check easier to pass (see the phase 2 plan). Compared with E6, the simulated band is
  much narrower (S&P std 5-95% band 0.98-1.29% vs 0.75-2.09%), because the real VIX steers the
  volatility; but S&P volatility clustering is weaker (ACF of |r| at lag 10: 0.18 [0.13, 0.26] vs
  real 0.32, outside the band; not a criterion) and bond kurtosis is lower (6.4 vs 83.5).
- **Validation:**

  | Model | 99% 20/80 | 99% 50/50 | 99% 80/20 | 95% 20/80 | 95% 50/50 | 95% 80/20 | Sum of K + C LR |
  |---|---|---|---|---|---|---|---|
  | VAE-monthly (E6) | 7 (K ✓, C ✓) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 44 (K ✓, C ✗) | 43 (K ✓, C ✗) | 31.3 |
  | **VAE-VIX** | 8 (K ✓, C ✓) | 11 (K ✓, C ✓) | 10 (K ✓, C ✓) | 51 (K ✗, C ✗) | 49 (K ✓, C ✓) | 49 (K ✓, C ✗) | 34.8 |

- **99% average ES vs average loss on violation days:** 0.64% vs 0.55% (20/80), 1.13% vs 1.17%
  (50/50), 1.80% vs 2.05% (80/20).
- **Checks:** VAE-monthly rows identical to E6; 38 retrainings per variant; 68 VAE-VIX forecasts
  had clipped inputs.
- **Conclusion:** VIX slightly improves the 99% counts and removes the 95% clustering for 50/50,
  but gives a lower average VaR and more 95% violations, so its total score is a bit worse than
  VAE-monthly. Passes realism, so it goes to the test run.

## E9 · VAE-longvol: failed the realism check · 2026-11-22
- **What:** VAE-monthly plus log volatility over 120 and 250 days per asset as conditions (16
  features instead of 12; 250 days of history, so training starts 190 days later).
- **Commit:** `c253c53`. **Outputs:** `results/E9_val_longvol/realism/` (`vae_realism.csv`,
  `realism_criteria.csv`, two PNGs). No backtest.
- **Realism (trained on 2004-2015): 5/6, FAILED** the stability criterion (all simulated |r| < 50%):
  one of 20 paths reached a 57.7% daily S&P move (the next worst 45.3%; 7 of 20 paths go beyond the
  real maximum of 11.6%). For comparison, the E6 reference passed with a worst path of 45.8%, so
  both designs overshoot; VAE-longvol crossed the pre-set limit. Also outside the band (not
  criteria): S&P ACF of |r| at lags 1 and 10 (0.17 and 0.15 vs real 0.27 and 0.32), i.e. weaker
  volatility clustering than the reference, and the median 60-day correlation (-0.11 vs -0.27).
- **Consequence (by the pre-registered rules):** VAE-longvol is not backtested and does not go to
  the test run. Because VAE-VIX and VAE-longvol did not both pass, E10 (VAE-VIX-longvol) and E11
  (HS+VAE-VIX-longvol) are not run. Nothing was changed to make it pass. Stopped here for the
  user's decision.

## E12 · Combined validation table and main model · 2026-11-22
- **What:** all phase 2 validation results (E6-E11) in one table, with the pre-registered
  main-model rule applied. No model was run; `src/collect_results.py` reads the saved tables and
  checks that rows shared between experiments equal E6 (they do: E7 2 models, E8 1 model).
- **Commit:** `521b781` (code: `df567b9`, with a pandas dtype fix in `521b781`; the first attempt
  crashed before saving anything).
- **Outputs:** `results/E12_val_summary/validation_table.csv` (every portfolio x level x model,
  all backtest columns plus Kupiec + Christoffersen LR), `validation_overview.csv` (the table
  below), `main_model.csv`.
- **Validation 2016-2018 (expected 7.5 at 99%, 37.7 at 95%):**

  | Exp. | Model | Realism | 99% 20/80 | 99% 50/50 | 99% 80/20 | 95% 20/80 | 95% 50/50 | 95% 80/20 | 99% ES / loss (50/50) | K + C LR |
  |---|---|---|---|---|---|---|---|---|---|---|
  | E6 | Historical sim. | - | 7 (K ✓, C ✗) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 46 (K ✓, C ✗) | 45 (K ✓, C ✗) | 1.49% / 1.45% | 52.6 |
  | E6 | Normal | - | 16 (K ✗, C ✗) | 26 (K ✗, C ✗) | 27 (K ✗, C ✗) | 52 (K ✗, C ✗) | 45 (K ✓, C ✗) | 45 (K ✓, C ✗) | 1.02% / 1.18% | 146.2 |
  | E6 | GARCH-normal | - | 11 (K ✓, C ✓) | 19 (K ✗, C ✓) | 15 (K ✗, C ✓) | 46 (K ✓, C ✗) | 36 (K ✓, C ✓) | 37 (K ✓, C ✓) | 0.96% / 1.12% | 35.9 |
  | E6 | GARCH-t | - | 10 (K ✓, C ✓) | 11 (K ✓, C ✓) | 11 (K ✓, C ✓) | 49 (K ✓, C ✗) | 36 (K ✓, C ✓) | 38 (K ✓, C ✓) | 1.18% / 1.14% | 24.2 |
  | E6 | **VAE-monthly** | 6/6 | 7 (K ✓, C ✓) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 44 (K ✓, C ✗) | 43 (K ✓, C ✗) | 1.19% / 1.30% | **31.3** |
  | E7 | HS+VAE-monthly | no new VAE | 6 (K ✓, C ✓) | 9 (K ✓, C ✓) | 9 (K ✓, C ✓) | 50 (K ✗, C ✗) | 45 (K ✓, C ✗) | 44 (K ✓, C ✗) | 1.34% / 1.52% | 36.2 |
  | E8 | VAE-VIX | 6/6 | 8 (K ✓, C ✓) | 11 (K ✓, C ✓) | 10 (K ✓, C ✓) | 51 (K ✗, C ✗) | 49 (K ✓, C ✓) | 49 (K ✓, C ✗) | 1.13% / 1.17% | 34.8 |
  | E9 | VAE-longvol | 5/6, failed | - | - | - | - | - | - | - | - |
  | E10 | VAE-VIX-longvol | not run | - | - | - | - | - | - | - | - |
  | E11 | HS+VAE-VIX-longvol | not run | - | - | - | - | - | - | - | - |

- **Main model (pre-registered rule: lowest Kupiec LR + Christoffersen LR among the VAE variants
  and blends): VAE-monthly, 31.3** (VAE-VIX 34.8, HS+VAE-monthly 36.2). GARCH-t (24.2) is a
  baseline and not a candidate. With few extreme days in validation, the VAE variants are within
  a few violations of each other, so the choice is weakly supported.
- **Choices for the test run (written before it, per the plan):** one run on 2019-2024 with the
  same data, portfolios, levels and backtest: the four baselines, VAE-monthly (main model),
  HS+VAE-monthly (w = 0.5) and VAE-VIX, i.e. every variant that passed the realism check; plus
  HS+VAE-monthly with w = 0.25 and w = 0.75 as a sensitivity analysis only. VAE-longvol, E10 and
  E11 are not tested. Whether to add an HS+VAE-VIX blend (not pre-registered; would first need its
  own validation entry) is open. **Status: the test run waits for the user's go-ahead.**
- **Replaced by amendment 1 (before any test run):** the main model is chosen on the test period
  instead; HS+VAE-VIX and VAE-vol120 were added (E13, E14); the updated list is in amendment 1.

## E13 · HS+VAE-VIX (blend, w = 0.5) on validation · 2026-11-22
- **What:** VaR and ES = 0.5 x historical simulation + 0.5 x VAE-VIX (amendment 1, replacing the
  planned HS+VAE-VIX-longvol). No new VAE (VAE-VIX passed realism in E8).
- **Commit:** `6b260f5` (amendment 1 and code committed before the run).
  **Outputs:** `results/E13_val_blend_vix/backtest/` (same files as E6).
- **Validation:** 99%: 7 (20/80), 10 (50/50), 10 (80/20), all K ✓ C ✓; 95%: 51 (K ✗, C ✗),
  45 (K ✓, C ✗), 47 (K ✓, C ✗). Kupiec + Christoffersen LR sum 38.2 (VAE-VIX alone 34.8,
  HS+VAE-monthly 36.2). 99% ES vs loss on violation days: 0.68%/0.67%, 1.31%/1.49%, 2.12%/2.42%.
- **Checks:** historical sim. rows identical to E6, VAE-VIX rows identical to E8; the blend equals
  0.5 x HS + 0.5 x VAE-VIX exactly.
- **Conclusion:** like the first blend, good 99% counts but 95% violations that cluster.

## E14 · VAE-vol120 on validation (one attempt) · 2026-11-22
- **What:** VAE-monthly plus log volatility over 120 days per asset (14 condition features: one
  per asset, so 14 and not 13 as written in amendment 1; 120 days of history). Written in
  amendment 1 before the run; one attempt, nothing adjusted.
- **Commit:** `6b260f5`. **Outputs:** `results/E14_val_vol120/realism/` (`vae_realism.csv`,
  `realism_criteria.csv`, two PNGs) and `results/E14_val_vol120/backtest/`.
- **Realism (trained on 2004-2015): 6/6 passed.** Weights checksum `dbf9720d98e1`. Worst simulated
  S&P day 44.9% (E6 reference 45.8%, VAE-longvol 57.7%); 6 of 20 paths go beyond the real maximum
  of 11.6%. Outside the band (not a criterion): S&P ACF of |r| at lag 10 (0.16 [0.05, 0.29] vs
  real 0.32), i.e. weaker volatility clustering, as for the other variants.
- **Validation:**

  | Model | 99% 20/80 | 99% 50/50 | 99% 80/20 | 95% 20/80 | 95% 50/50 | 95% 80/20 | Sum of K + C LR |
  |---|---|---|---|---|---|---|---|
  | VAE-monthly (E6) | 7 (K ✓, C ✓) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 44 (K ✓, C ✗) | 43 (K ✓, C ✗) | 31.3 |
  | **VAE-vol120** | 9 (K ✓, C ✓) | 15 (K ✗, C ✓) | 13 (K ✓, C ✓) | 52 (K ✗, C ✗) | 46 (K ✓, C ✗) | 45 (K ✓, C ✗) | 41.2 |

- **99% ES vs loss on violation days:** 0.61%/0.58% (20/80), 1.16%/1.16% (50/50), 1.89%/2.07% (80/20).
- **Checks:** VAE-monthly rows identical to E6; 38 retrainings each, the first VAE-vol120 training
  equals the realism model (`dbf9720d98e1`); 80 VAE-vol120 forecasts had clipped inputs (VAE-monthly 58).
- **Conclusion:** passes realism, so by amendment 1 it goes to the test run, but on validation it
  is the weakest VAE variant (slightly lower VaR, more violations at both levels).

## E15 · Combined validation table (E6-E14) · 2026-11-22
- **What:** E12's table with E13 and E14 added (`python -m src.collect_results --experiment
  E15_val_summary`). No main model is picked: by amendment 1 it is chosen on the test period.
  Shared rows were checked identical to E6.
- **Commit:** `6b260f5`. **Outputs:** `results/E15_val_summary/validation_table.csv`,
  `validation_overview.csv`.
- **Validation 2016-2018 (expected 7.5 at 99%, 37.7 at 95%):**

  | Exp. | Model | Realism | 99% 20/80 | 99% 50/50 | 99% 80/20 | 95% 20/80 | 95% 50/50 | 95% 80/20 | 99% ES / loss (50/50) | K + C LR |
  |---|---|---|---|---|---|---|---|---|---|---|
  | E6 | Historical sim. | - | 7 (K ✓, C ✗) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 46 (K ✓, C ✗) | 45 (K ✓, C ✗) | 1.49% / 1.45% | 52.6 |
  | E6 | Normal | - | 16 (K ✗, C ✗) | 26 (K ✗, C ✗) | 27 (K ✗, C ✗) | 52 (K ✗, C ✗) | 45 (K ✓, C ✗) | 45 (K ✓, C ✗) | 1.02% / 1.18% | 146.2 |
  | E6 | GARCH-normal | - | 11 (K ✓, C ✓) | 19 (K ✗, C ✓) | 15 (K ✗, C ✓) | 46 (K ✓, C ✗) | 36 (K ✓, C ✓) | 37 (K ✓, C ✓) | 0.96% / 1.12% | 35.9 |
  | E6 | GARCH-t | - | 10 (K ✓, C ✓) | 11 (K ✓, C ✓) | 11 (K ✓, C ✓) | 49 (K ✓, C ✗) | 36 (K ✓, C ✓) | 38 (K ✓, C ✓) | 1.18% / 1.14% | 24.2 |
  | E6 | VAE-monthly | 6/6 | 7 (K ✓, C ✓) | 12 (K ✓, C ✓) | 13 (K ✓, C ✓) | 48 (K ✓, C ✗) | 44 (K ✓, C ✗) | 43 (K ✓, C ✗) | 1.19% / 1.30% | 31.3 |
  | E7 | HS+VAE-monthly | no new VAE | 6 (K ✓, C ✓) | 9 (K ✓, C ✓) | 9 (K ✓, C ✓) | 50 (K ✗, C ✗) | 45 (K ✓, C ✗) | 44 (K ✓, C ✗) | 1.34% / 1.52% | 36.2 |
  | E8 | VAE-VIX | 6/6 | 8 (K ✓, C ✓) | 11 (K ✓, C ✓) | 10 (K ✓, C ✓) | 51 (K ✗, C ✗) | 49 (K ✓, C ✓) | 49 (K ✓, C ✗) | 1.13% / 1.17% | 34.8 |
  | E13 | HS+VAE-VIX | no new VAE | 7 (K ✓, C ✓) | 10 (K ✓, C ✓) | 10 (K ✓, C ✓) | 51 (K ✗, C ✗) | 45 (K ✓, C ✗) | 47 (K ✓, C ✗) | 1.31% / 1.49% | 38.2 |
  | E14 | VAE-vol120 | 6/6 | 9 (K ✓, C ✓) | 15 (K ✗, C ✓) | 13 (K ✓, C ✓) | 52 (K ✗, C ✗) | 46 (K ✓, C ✗) | 45 (K ✓, C ✗) | 1.16% / 1.16% | 41.2 |
  | E9 | VAE-longvol | 5/6, failed | - | - | - | - | - | - | - | - |
  | E10 | VAE-VIX-longvol | not run | - | - | - | - | - | - | - | - |
  | E11 | HS+VAE-VIX-longvol | not run | - | - | - | - | - | - | - | - |

- **Goes to the test run (amendment 1, point 5):** the four baselines, VAE-monthly, VAE-VIX,
  VAE-vol120, HS+VAE-monthly and HS+VAE-VIX (w = 0.5), plus w = 0.25 and 0.75 for both blends as
  a sensitivity analysis. The main model is chosen there. **Status: waits for the user's go-ahead.**

## E17 · Realism check on 2004-2018 (^SP500TR) · 2026-11-27
- **What:** amendment 3 point 3: the realism check of E3 (train on 2004-2018, compare with real
  2004-2018 returns, same 6 criteria, 20 paths, seed 42) on the new data, for the models used at
  the start of the test period. Written and committed (`be77580`) before the run; reported
  whatever the outcome; nothing in E16 was re-run or changed.
- **Commit:** `be77580`. **Outputs:** `results/E17_realism_2004_2018/<VAE-monthly|VAE-VIX|VAE-vol120>/`
  (`vae_realism.csv`, `realism_criteria.csv`, `vae_realism_stylized.png`, `vae_realism_conditional.png`).
- **Same models as in the test run:** each realism model has the same weights checksum as that
  variant's first training in E16 (data up to 2018-12-31): VAE-monthly design `3665cf052ee4` (also
  the first, and for VAE-frozen the only, training of VAE-frozen and VAE-yearly), VAE-VIX
  `f2c8bca6f60c`, VAE-vol120 `6fb95fe99411`.
- **Results:**

  | Design | Criteria | Failed criterion | Worst simulated S&P day |
  |---|---|---|---|
  | VAE-monthly design (VAE-frozen, VAE-monthly, VAE-yearly) | **6/6** | none | 43.6% |
  | VAE-VIX | **5/6, failed** | fat tails: the real S&P 1% and 99% quantiles (-3.42%, 3.19%) lie outside the simulated 5-95% bands ([-3.23, -2.58] and [2.66, 3.10]) | 35.2% |
  | VAE-vol120 | **5/6, failed** | correlation: the real stock-bond correlation (-0.135) lies just outside the simulated band ([-0.302, -0.141]); simulated too negative (median -0.247) | 35.2% |

- **Notes:** VAE-VIX passed on 2004-2015 (E8) but not on 2004-2018. Conditioning on the real VIX
  path makes its simulated bands narrow (S&P std 0.95-1.16% vs real 1.16%), and its simulated
  quantiles are too light for S&P, so the narrow band misses the real value; this goes against the
  expectation in the phase 2 plan that real VIX makes the check easier. VAE-vol120's failure is
  marginal (the real value is 0.006 outside the band). As in E3 and E6, all three overshoot the
  real maximum S&P day (11.6%) in some paths, and bond skew and kurtosis are not reproduced.
- **Consequence:** reported only, as amendment 3 says. VAE-VIX is one of the 9 main-text models and
  VAE-vol120 is in the appendix; whether this changes how they are presented is the user's decision.
  Decided in amendment 4: VAE-VIX moves to the appendix; the main text has 8 models.

## E16 · Test run 2019-2024 (one run, ^SP500TR) · 2026-11-22, logged 2026-11-27
- **What:** the one test run of phase 2: 15 models through the same backtest (amendments 1-2).
  Logged after amendments 3-4, which set the report's 8 main-text models; the other 7 are the
  appendix. The run's main-model output (`results/E16_test/main_model/`, HS+VAE-monthly with 18.9;
  `src/pick_main.py`) is kept but no longer used (amendment 3).
- **Commit:** `7063020` (code, model set and amendment 2 committed before the run).
- **Outputs:** `results/E16_test/backtest/` (`var_backtest_<portfolio>.csv`, `var_forecasts_<portfolio>.csv`,
  `var_backtest_<portfolio>_<99|95>.png` with 15 panels, `vae_fits.csv`, `vae_clipped_days.csv`);
  `results/E16_test/main_model/` (`test_table.csv`, `test_overview.csv`, `main_model.csv`).
- **Settings:** test 2019-01-02 to 2024-12-31, 1,510 days (expected 15.1 violations at 99%, 75.5
  at 95%); history from 2004; VAEs as in phase 2 (77 epochs, seed 42, 10,000 scenarios); VAE-monthly,
  VAE-VIX, VAE-vol120 retrained every 20 days (76 trainings each), VAE-yearly every 252 (6),
  VAE-frozen once (data up to 2018-12-31).
- **Main text, 99% (violations; K = Kupiec, C = Christoffersen):**

  | Model | 20/80 | 50/50 | 80/20 |
  |---|---|---|---|
  | Historical sim. | 20 (K ✓, C ✗) | 20 (K ✓, C ✗) | 21 (K ✓, C ✗) |
  | Normal | 29 (K ✗, C ✗) | 31 (K ✗, C ✗) | 33 (K ✗, C ✗) |
  | GARCH-normal | 39 (K ✗, C ✓) | 35 (K ✗, C ✓) | 34 (K ✗, C ✓) |
  | GARCH-t | 32 (K ✗, C ✓) | 29 (K ✗, C ✓) | 25 (K ✗, C ✓) |
  | VAE-frozen | 36 (K ✗, C ✓) | 29 (K ✗, C ✓) | 33 (K ✗, C ✓) |
  | VAE-monthly | 28 (K ✗, C ✓) | 24 (K ✗ p=0.034, C ✓) | 28 (K ✗, C ✓) |
  | VAE-yearly | 29 (K ✗, C ✓) | 26 (K ✗, C ✓) | 29 (K ✗, C ✓) |
  | **HS+VAE-monthly** | **15 (K ✓, C ✗ p=0.007)** | **17 (K ✓, C ✗ p=0.013)** | **17 (K ✓, C ✓)** |

- **Main text, 95% (expected 75.5):**

  | Model | 20/80 | 50/50 | 80/20 |
  |---|---|---|---|
  | Historical sim. | 81 (K ✓, C ✗) | 70 (K ✓, C ✓) | 64 (K ✓, C ✓) |
  | Normal | 64 (K ✓, C ✗) | 63 (K ✓, C ✓) | 62 (K ✓, C ✓) |
  | GARCH-normal | 98 (K ✗, C ✓) | 97 (K ✗, C ✓) | 104 (K ✗, C ✓) |
  | GARCH-t | 104 (K ✗, C ✓) | 102 (K ✗, C ✓) | 119 (K ✗, C ✓) |
  | VAE-frozen | 120 (K ✗, C ✓) | 102 (K ✗, C ✓) | 97 (K ✗, C ✓) |
  | VAE-monthly | 105 (K ✗, C ✓) | 101 (K ✗, C ✓) | 98 (K ✗, C ✓) |
  | VAE-yearly | 111 (K ✗, C ✓) | 100 (K ✗, C ✓) | 98 (K ✗, C ✓) |
  | **HS+VAE-monthly** | **85 (K ✓, C ✓)** | **76 (K ✓, C ✓)** | **71 (K ✓, C ✓)** |

- **Main text, average ES vs average realised loss on violation days (99%; 95%):**

  | Model | 99% 20/80 | 99% 50/50 | 99% 80/20 | 95% 20/80 | 95% 50/50 | 95% 80/20 |
  |---|---|---|---|---|---|---|
  | Historical sim. | 1.71 / 1.58 | 2.87 / 2.68 | 4.17 / 3.83 | 0.91 / 0.93 | 1.64 / 1.68 | 2.49 / 2.60 |
  | Normal | 1.07 / 1.36 | 1.77 / 2.19 | 2.66 / 3.27 | 0.82 / 1.03 | 1.37 / 1.70 | 2.05 / 2.60 |
  | GARCH-normal | 0.94 / 1.00 | 1.50 / 1.61 | 2.23 / 2.23 | 0.72 / 0.79 | 1.15 / 1.17 | 1.71 / 1.71 |
  | GARCH-t | 1.10 / 1.11 | 1.90 / 1.69 | 2.88 / 2.24 | 0.75 / 0.78 | 1.25 / 1.18 | 1.87 / 1.72 |
  | VAE-frozen | 1.10 / 1.09 | 1.87 / 1.70 | 2.90 / 2.47 | 0.72 / 0.75 | 1.23 / 1.26 | 1.91 / 1.89 |
  | VAE-monthly | 1.16 / 1.16 | 1.88 / 1.97 | 2.86 / 2.58 | 0.76 / 0.79 | 1.24 / 1.25 | 1.89 / 1.89 |
  | VAE-yearly | 1.14 / 1.20 | 1.88 / 1.96 | 2.88 / 2.59 | 0.75 / 0.78 | 1.24 / 1.26 | 1.90 / 1.90 |
  | HS+VAE-monthly | 1.43 / 1.78 | 2.38 / 2.52 | 3.52 / 3.71 | 0.84 / 0.90 | 1.44 / 1.57 | 2.19 / 2.35 |

  (percent; ES first, then the average loss on the days the VaR was violated)
- **Kupiec + Christoffersen LR, summed over 3 portfolios x 2 levels (lower = closer to correct
  coverage and no clustering):** HS+VAE-monthly 18.9, VAE-monthly 55.0, historical sim. 58.8,
  VAE-yearly 65.2, GARCH-t 79.5, Normal 84.1, VAE-frozen 87.4, GARCH-normal 97.8.
- **99% violations per year, 50/50, 2019-2024:** historical sim. 0/11/0/7/0/2; GARCH-t 3/7/7/4/2/6;
  VAE-frozen 3/9/7/4/2/4; VAE-monthly 3/9/6/2/0/4; VAE-yearly 3/9/6/4/0/4; HS+VAE-monthly 3/8/0/3/0/3.
- **Appendix models** (99% violations 20/80, 50/50, 80/20; 95%; LR sum): VAE-VIX 27, 22, 19; 103, 88,
  84; 36.1. VAE-vol120 25, 27, 29; 117, 98, 99; 64.2. HS+VAE-VIX 14, 17, 16; 85, 70, 68; 28.7.
  Sensitivity: HS+VAE-monthly w = 0.25: 19, 18, 17; 94, 81, 78; 15.2 and w = 0.75: 16, 19, 19;
  84, 73, 68; 33.3. HS+VAE-VIX w = 0.25: 19, 17, 17; 90, 76, 70; 22.4 and w = 0.75: 15, 18, 18;
  83, 71, 65; 37.7. Full tables in `results/E16_test/main_model/test_overview.csv`.
- **Checks:** 1,510 forecast days per model and portfolio; the first training of VAE-monthly,
  VAE-yearly and VAE-frozen is the same model (`3665cf052ee4`, = E17), so their first 20 forecasts
  are identical; VAE-VIX `f2c8bca6f60c` and VAE-vol120 `6fb95fe99411` also equal E17; every blend
  equals w x HS + (1 - w) x VAE (largest difference 3e-17). Clipped inputs: VAE-frozen 122,
  VAE-yearly 90, VAE-monthly 52, VAE-VIX 52, VAE-vol120 52 forecasts. The three 52s are the same
  days (March-April 2020, May-June 2021, October-December 2022); an independent recount
  (retraining at every logged date) confirmed 52 for VAE-VIX and VAE-vol120: their extra features
  (VIX, 120-day volatility) were out of range on some days, but only on days already clipped by the
  shared features. Run time 75 min wall clock (12 min CPU).
- **Compared with phase 1 (`^GSPC`, E5), 99% 20/80, 50/50, 80/20:** baselines nearly unchanged
  (GARCH-normal 50/50 35 vs 34, the rest identical); VAE-frozen 36/29/33 vs 36/30/32, VAE-monthly
  28/24/28 vs 29/25/29, VAE-yearly 29/26/29 vs 30/26/29.
- **Conclusion:** among the 8 main-text models, HS+VAE-monthly is the only one with the right number
  of violations at both levels for all three portfolios (Kupiec ✓ everywhere), but at 99% its
  violations cluster for 20/80 and 50/50 (Christoffersen ✗), as historical simulation's do, and its
  99% ES is below the average realised loss (e.g. 2.38% vs 2.52% for 50/50). The three pure VAEs
  behave like GARCH-t: violations spread out (Christoffersen ✓) but too many (Kupiec ✗ at both
  levels); retraining (monthly, yearly) gives fewer violations than frozen. Historical simulation
  passes Kupiec at 99% with clustered violations (11 of 20 in 2020 for 50/50).
- **Added later:** the control HS+GARCH-t (amendment 5) is in E18, with the main table of all 8
  main-text models plus the control.

## E18 · Control HS+GARCH-t on the test period · 2026-11-27
- **What:** amendment 5: VaR and ES = 0.5 x historical sim. + 0.5 x GARCH-t, run once on the test
  period with the same backtest, to see whether HS+VAE-monthly's gain comes from the VAE or from
  mixing a fast and a slow model. Added after the E16 results were seen; a control, not a candidate.
- **Commit:** `727074e` (amendment 5 and the `control` model set committed before the run).
- **Outputs:** `results/E18_test_control/backtest/` (same files as E16; models historical sim.,
  GARCH-t and HS+GARCH-t).
- **Checks:** the historical sim. and GARCH-t rows are identical to E16 (daily forecasts, all
  portfolios); the blend equals 0.5 x HS + 0.5 x GARCH-t exactly. Run time 18 s.
- **Main table, test 2019-2024 (1,510 days; expected 15.1 at 99%, 75.5 at 95%):**

  | Model | 99% 20/80 | 99% 50/50 | 99% 80/20 | 95% 20/80 | 95% 50/50 | 95% 80/20 | K + C LR (sum of 6) |
  |---|---|---|---|---|---|---|---|
  | Historical sim. | 20 (K ✓, C ✗) | 20 (K ✓, C ✗) | 21 (K ✓, C ✗) | 81 (K ✓, C ✗) | 70 (K ✓, C ✓) | 64 (K ✓, C ✓) | 58.8 |
  | Normal | 29 (K ✗, C ✗) | 31 (K ✗, C ✗) | 33 (K ✗, C ✗) | 64 (K ✓, C ✗) | 63 (K ✓, C ✓) | 62 (K ✓, C ✓) | 84.1 |
  | GARCH-normal | 39 (K ✗, C ✓) | 35 (K ✗, C ✓) | 34 (K ✗, C ✓) | 98 (K ✗, C ✓) | 97 (K ✗, C ✓) | 104 (K ✗, C ✓) | 97.8 |
  | GARCH-t | 32 (K ✗, C ✓) | 29 (K ✗, C ✓) | 25 (K ✗, C ✓) | 104 (K ✗, C ✓) | 102 (K ✗, C ✓) | 119 (K ✗, C ✓) | 79.5 |
  | VAE-frozen | 36 (K ✗, C ✓) | 29 (K ✗, C ✓) | 33 (K ✗, C ✓) | 120 (K ✗, C ✓) | 102 (K ✗, C ✓) | 97 (K ✗, C ✓) | 87.4 |
  | VAE-monthly | 28 (K ✗, C ✓) | 24 (K ✗, C ✓) | 28 (K ✗, C ✓) | 105 (K ✗, C ✓) | 101 (K ✗, C ✓) | 98 (K ✗, C ✓) | 55.0 |
  | VAE-yearly | 29 (K ✗, C ✓) | 26 (K ✗, C ✓) | 29 (K ✗, C ✓) | 111 (K ✗, C ✓) | 100 (K ✗, C ✓) | 98 (K ✗, C ✓) | 65.2 |
  | HS+VAE-monthly | 15 (K ✓, C ✗) | 17 (K ✓, C ✗) | 17 (K ✓, C ✓) | 85 (K ✓, C ✓) | 76 (K ✓, C ✓) | 71 (K ✓, C ✓) | 18.9 |
  | **HS+GARCH-t (control)** | 20 (K ✓, C ✗) | 14 (K ✓, C ✓) | 17 (K ✓, C ✓) | 80 (K ✓, C ✓) | 77 (K ✓, C ✓) | 71 (K ✓, C ✓) | **14.8** |

- **ES vs average loss on violation days, HS+GARCH-t (percent):** 99%: 1.40 / 1.56 (20/80),
  2.38 / 2.39 (50/50), 3.53 / 3.70 (80/20); 95%: 0.83 / 0.92, 1.44 / 1.57, 2.18 / 2.39.
  HS+VAE-monthly 99%: 1.43 / 1.78, 2.38 / 2.52, 3.52 / 3.71.
- **50/50 at 99%:** violations per year 2019-2024: HS+GARCH-t 2/5/0/4/0/3, HS+VAE-monthly
  3/8/0/3/0/3; 13 of HS+GARCH-t's 14 violation days are also HS+VAE-monthly violations. The two
  blends' daily 99% VaR correlate 0.92 (VAE-monthly and GARCH-t themselves: 0.88).
- **Conclusion:** the control does as well as HS+VAE-monthly or slightly better (Kupiec ✓ in all
  six cases; Christoffersen ✗ only for 20/80 at 99%, against two for HS+VAE-monthly; score 14.8 vs
  18.9; ES slightly closer to the realised loss). So the gain of HS+VAE-monthly over its parts
  comes from combining a slow and a fast model, not from the VAE: replacing the VAE with GARCH-t
  gives the same or a better result. Caveat: the control was chosen after the test results were
  seen; the holdout run is the clean check.

## E19 · Holdout run (final test) · 2026-11-29
- **What:** the one holdout run: the 8 main-text models and the HS+GARCH-t control, same settings
  as in the test run, judged with the pre-registered holdout checks (written before any holdout
  data was downloaded; check 6 added the same day, also before).
- **Commits:** freeze `dba36fe`; checks `3809539` and `e324e5f`; holdout code `c9d6daf` (only data
  loading, reporting and the run script changed after the freeze; `var_models.py`, `vae.py` and
  the model settings are unchanged, checked with `git diff dba36fe`).
- **Outputs:** `results/E19_holdout/backtest/` (as E16, with new columns `Rate CI low/high`
  (Clopper-Pearson) and `Avg ES when violated`), `results/E19_holdout/checks/` (`holdout_checks.csv`,
  `holdout_check_details.csv`, `kupiec_rejections_99.csv`).
- **Data:** first download of the holdout (`data/yf_close_holdout.csv`, from 2024-12-02, git-ignored);
  2025-01-02 to 2026-11-27 = 478 days, so 4.8 violations expected at 99% and 23.9 at 95%. The
  2004-2024 data and cache were not changed. Every forecast uses data up to the day before.
- **Models:** VAE-frozen is the 2004-2018 model (`3665cf052ee4`); VAE-monthly (24 trainings) and
  VAE-yearly (2) start with a training on data up to 2024-12-31 (`1caf6a9edec8`), so their
  retraining dates are not continuous with the test run (there they last retrained 2024-12-16
  and 2024-01-03). Blends equal w x HS + (1 - w) x fast part exactly. Clipped inputs: VAE-frozen 103,
  VAE-yearly 38, VAE-monthly 15 forecasts. Run time 1.5 min.
- **99% (expected 4.8; violations, K/C, 95% CI of the rate):**

  | Model | 20/80 | 50/50 | 80/20 |
  |---|---|---|---|
  | Historical sim. | 4 (K ✓, C ✗) [0.2-2.1%] | 7 (K ✓, C ✓) [0.6-3.0%] | 8 (K ✓, C ✓) [0.7-3.3%] |
  | Normal | 9 (K ✓, C ✓) [0.9-3.5%] | 9 (K ✓, C ✓) [0.9-3.5%] | 9 (K ✓, C ✓) [0.9-3.5%] |
  | GARCH-normal | 7 (K ✓, C ✓) [0.6-3.0%] | 8 (K ✓, C ✓) [0.7-3.3%] | 10 (K ✗, C ✓) [1.0-3.8%] |
  | GARCH-t | 6 (K ✓, C ✓) [0.5-2.7%] | 7 (K ✓, C ✓) [0.6-3.0%] | 9 (K ✓, C ✓) [0.9-3.5%] |
  | VAE-frozen | 9 (K ✓, C ✓) [0.9-3.5%] | 10 (K ✗, C ✓) [1.0-3.8%] | 8 (K ✓, C ✓) [0.7-3.3%] |
  | VAE-monthly | 6 (K ✓, C ✓) [0.5-2.7%] | 8 (K ✓, C ✓) [0.7-3.3%] | 7 (K ✓, C ✓) [0.6-3.0%] |
  | VAE-yearly | 8 (K ✓, C ✓) [0.7-3.3%] | 7 (K ✓, C ✓) [0.6-3.0%] | 7 (K ✓, C ✓) [0.6-3.0%] |
  | HS+VAE-monthly | 4 (K ✓, C ✓) [0.2-2.1%] | 7 (K ✓, C ✓) [0.6-3.0%] | 7 (K ✓, C ✓) [0.6-3.0%] |
  | HS+GARCH-t (control) | 5 (K ✓, C ✗) [0.3-2.4%] | 6 (K ✓, C ✓) [0.5-2.7%] | 8 (K ✓, C ✓) [0.7-3.3%] |

- **95% (expected 23.9):**

  | Model | 20/80 | 50/50 | 80/20 |
  |---|---|---|---|
  | Historical sim. | 23 (K ✓, C ✓) [3.1-7.1%] | 29 (K ✓, C ✗) [4.1-8.6%] | 29 (K ✓, C ✓) [4.1-8.6%] |
  | Normal | 23 (K ✓, C ✓) [3.1-7.1%] | 27 (K ✓, C ✓) [3.8-8.1%] | 30 (K ✓, C ✓) [4.3-8.8%] |
  | GARCH-normal | 22 (K ✓, C ✓) [2.9-6.9%] | 24 (K ✓, C ✓) [3.2-7.4%] | 32 (K ✓, C ✓) [4.6-9.3%] |
  | GARCH-t | 26 (K ✓, C ✓) [3.6-7.9%] | 24 (K ✓, C ✓) [3.2-7.4%] | 35 (K ✗, C ✓) [5.2-10.0%] |
  | VAE-frozen | 47 (K ✗, C ✓) [7.3-12.9%] | 35 (K ✗, C ✓) [5.2-10.0%] | 35 (K ✗, C ✓) [5.2-10.0%] |
  | VAE-monthly | 39 (K ✗, C ✓) [5.9-11.0%] | 35 (K ✗, C ✓) [5.2-10.0%] | 36 (K ✗, C ✓) [5.3-10.3%] |
  | VAE-yearly | 38 (K ✗, C ✓) [5.7-10.7%] | 36 (K ✗, C ✓) [5.3-10.3%] | 39 (K ✗, C ✓) [5.9-11.0%] |
  | HS+VAE-monthly | 24 (K ✓, C ✓) [3.2-7.4%] | 31 (K ✓, C ✓) [4.4-9.1%] | 30 (K ✓, C ✓) [4.3-8.8%] |
  | HS+GARCH-t (control) | 24 (K ✓, C ✓) [3.2-7.4%] | 27 (K ✓, C ✓) [3.8-8.1%] | 29 (K ✓, C ✓) [4.1-8.6%] |

- **ES on the violation days vs average loss on those days (percent, 99%):** historical sim.
  1.09/1.12, 1.82/1.91, 2.87/3.00; Normal 0.92/0.97, 1.36/1.80, 1.99/2.89; GARCH-normal 0.80/0.89,
  1.27/1.70, 1.89/2.53; GARCH-t 0.94/0.94, 1.49/1.80, 2.16/2.59; VAE-frozen 0.89/0.82, 1.52/1.62,
  2.42/2.78; VAE-monthly 0.83/0.78, 1.44/1.65, 2.53/2.97; VAE-yearly 0.95/0.83, 1.46/1.72, 2.27/2.76;
  HS+VAE-monthly 1.11/0.97, 1.86/1.88, 2.78/2.97; HS+GARCH-t 1.13/1.08, 1.66/1.85, 2.62/2.85
  (20/80, 50/50, 80/20). 95% values in `var_backtest_<portfolio>.csv`.
- **Kupiec + Christoffersen LR, sum of 6 (not comparable with the test-period sums: 478 vs 1,510
  days):** HS+VAE-monthly 12.1, HS+GARCH-t 17.3, GARCH-normal 20.5, Normal 21.1, historical sim.
  22.2, GARCH-t 22.2, VAE-monthly 33.0, VAE-yearly 38.3, VAE-frozen 45.1.
- **Timing:** most 99% violations fell in April 2025 (50/50: 2-4 per model in 2025 Q2).
- **Pre-registered checks (95% level; check 6 at 99%):**

  | Check | 20/80 | 50/50 | 80/20 | Verdict |
  |---|---|---|---|---|
  | 1 Blends have fewer violations than GARCH-t and VAE-monthly | ✓ | ✗ (HS+VAE-monthly 31 > GARCH-t 24) | ✓ | **partly** |
  | 2 GARCH-t and the VAEs have more violations than expected | ✓ | ✓ | ✓ | **confirmed** |
  | 3 The two blends are alike (counts inside each other's CI, shared days >= 2/3) | ✓ (92%) | ✓ (100%) | ✓ (93%) | **confirmed** |
  | 4 VAE-monthly has at most as many violations as VAE-frozen | ✓ (39 vs 47) | ✓ (35 vs 35) | ✗ (36 vs 35) | **partly** |
  | 5 HS lower than in the test period, blends get less help | ✗ (HS lower, but HS+VAE-monthly's advantage grew: 0.38 vs 0.19) | ✓ | ✓ | **partly** |
  | 6 VAE-monthly ES within 10% of the loss on 99% violation days | ✓ (6%) | ✗ (13%) | ✗ (15%) | **partly** |

  Check 2 counts by direction: GARCH-t's 95% counts (26, 24, 35 vs 23.9 expected) are above
  expected but pass Kupiec in two portfolios; the VAEs are clearly above (Kupiec ✗ everywhere).
  Check 5 details: HS's average 95% VaR 0.53% / 0.78% / 1.23% (test 0.57% / 1.01% / 1.57%);
  advantage of HS+GARCH-t over GARCH-t 0.08 / -0.13 / 0.17 (test 0.23 / 0.25 / 0.40), of
  HS+VAE-monthly over VAE-monthly 0.38 / 0.11 / 0.17 (test 0.19 / 0.25 / 0.28). Check 6: average
  ES vs loss on VAE-monthly's 99% violation days 0.83% vs 0.78%, 1.44% vs 1.65%, 2.53% vs 2.97%
  (6, 8 and 7 days): ES too low for 50/50 and 80/20.
- **99%, clear deviations only:** Kupiec rejects VAE-frozen for 50/50 (10 violations) and
  GARCH-normal for 80/20 (10); everything else at 99% is within the 2-9 range.
- **Conclusion:** the test-period finding that holds most clearly is that the VAEs give too many
  95% violations (all three, all portfolios, Kupiec ✗), while their violations do not cluster. The
  two blends are again alike (92-100% shared violation days), so the holdout repeats the E18
  conclusion: the blend's result does not depend on the VAE. Unlike the test period, GARCH-t is
  close to correct at 95% in two portfolios, so the blends are not clearly better than GARCH-t
  there (check 1 partly). VAE-monthly's ES on violation days is close for 20/80 but too low for the
  stock-heavy portfolios. With 478 days the 99% results are weak evidence either way. No result
  was changed after the run.

## R1 · Report figure: 50/50 at 99% on the test period · 2026-11-29
- **What:** a backtest figure for the report, drawn from saved forecasts (no model re-run):
  historical sim., GARCH-t, VAE-monthly, HS+VAE-monthly (from E16) and HS+GARCH-t (from E18), 50/50
  portfolio, 99% VaR, test period 2019-2024. Same style and fixed model colours as the other
  backtest figures (the two blends share the blend colour; panel titles name the models).
- **Commit:** `16f7995` (`src/report_figures.py`; first commit `53e676b` had an f-string syntax
  error and produced nothing). **Output:** `results/R1_report_figures/var_backtest_test_50-50_99.png`.
- **Check:** the five sources have identical realised returns; violations in the figure equal the
  tables: 20, 29, 24, 17, 14 (expected 15.1).

## R2 · Report figure with its own colour for HS+GARCH-t · 2026-11-29
- **What:** R1's figure again, but HS+GARCH-t now has a fixed colour of its own (aqua `#1baf7a`)
  instead of the shared blend red, so it is distinct from HS+VAE-monthly. All 8 palette colours
  were already used by a model, so HS+GARCH-t shares aqua with GARCH-normal, which is not in this
  figure. R1 is kept as it was.
- **Commit:** `3cfa854` (`MODEL_COLORS` in `src/backtest.py`, figure list in `src/report_figures.py`).
- **Output:** `results/R2_report_figures/var_backtest_test_50-50_99_v2.png`. Violations as in R1:
  20, 29, 24, 17, 14 (expected 15.1).

## R3 · Clipping of VAE-monthly's inputs in the test run (E16), with a report figure · 2026-11-30
- **What:** per condition feature, on how many test-period forecasts VAE-monthly clipped it, and
  when. No model was trained or run: each retraining's clipping range is the min and max of the
  features over its training data (standardized with that data, as in `fit_generator`), recomputed
  from the data and E16's retraining dates. The recount finds exactly E16's 52 clipped forecasts.
- **Commits:** `fea0ae7` (`src/clipping_report.py`), `ba33c14` (v2 of the figure).
- **Outputs (new files in `results/R1_report_figures/`, nothing overwritten):**
  `clipping_vae_monthly_test_counts.csv`, `clipping_vae_monthly_test_days.csv` (one row per
  forecast day and clipped feature), `clipping_vae_monthly_test.png` (v1: the min/max labels sit on
  the dashed lines; kept as produced) and `clipping_vae_monthly_test_v2.png` (labels beside the
  plot; the v2 run checked that the count tables were identical instead of rewriting them) and
  `clipping_vae_monthly_test_v3.png` (as v2, with the year 2019 labelled on the x axis; commit
  `47313e9`; the count tables were again checked identical). v3 is the version for the report.
- **Days clipped per feature (of 1,510 forecasts; forecast days):**

  | Feature | Days | Side | Periods |
  |---|---|---|---|
  | 60-day correlation | 25 | above max | 2022-10-04 to 10-21 (14), 10-26 (1), 11-11 to 11-18 (6), 12-01 (1), 12-05 to 12-07 (3) |
  | 20-day volatility SP500 | 15 | above max | 2020-03-19 to 2020-04-08 |
  | 20-day correlation | 8 | above max | 2021-06-01 to 2021-06-10 |
  | 5-day volatility SP500 | 5 | above max | 2020-03-16 to 2020-03-20 |
  | 20-day return SP500 | 4 | below min | 2020-03-17, 03-19, 03-23 to 03-24 |
  | last-day return SP500 | 2 | below min | 2020-03-13, 2020-03-17 |
  | the other 6 (all bond features, 60-day volatility SP500) | 0 | | |

  Together 59 feature-days on 52 forecasts (in March 2020 several features were clipped on the same day).
- **Figure (v2):** the two features clipped most often (60-day stock-bond correlation, 20-day S&P
  volatility) through 2019-2024 in natural units (2004-2018 standardization), dashed lines at
  their 2004-2018 min and max, VAE-monthly's clipped forecasts marked. In 2023-2024 the 60-day
  correlation reaches the 2004-2018 maximum again without being clipped, because the monthly
  retrainings had by then taken the 2022 values into their training range.
- **Reading:** clipping happened in two episodes: the March-April 2020 crash (S&P volatility and
  returns beyond 2008) and the 2021-2022 shift to positive stock-bond correlation. Bond inputs were
  never clipped.
