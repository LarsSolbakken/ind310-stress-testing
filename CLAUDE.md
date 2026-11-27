# CLAUDE.md

University course project IND310. The user is a beginner: explain steps briefly
and say why they are done.

## Project
Generate market stress scenarios with a VAE (later a GAN), compute VaR/CVaR,
compare against historical simulation, normal distribution and GARCH, backtest
with the Kupiec test, and do CVaR portfolio optimization.

## Data
- Daily prices 2004–2024 from yfinance, stored in `data/` (git-ignored).
- Assets: S&P 500 total return (^SP500TR; E1-E5 used ^GSPC) and AGG via yfinance; ^VIX is loaded
  as a level with `load_vix()`, not as an asset (OSEBX loader is commented out in `src/data.py`; add
  assets in `YF_TICKERS`). `src/data.py:load_data()` returns (train, test) simple returns. Cache
  `data/yf_close.csv` has one column per ticker (`data/yf_prices.csv` is the old ^GSPC cache).
- Strict split: train 2004–2018, test 2019–2024. Never fit anything on test data.
- 2025 onwards is the final holdout: never download or use it (`check_no_holdout` in `src/data.py`),
  except for the one final holdout run after the test run (RESULTS.md, amendment 1; needs the user's go-ahead).

## Experiment rules (to avoid overfitting the test period)
- All development happens on the validation period 2016–2018, with training on data up to and
  including 2015 (`--period validation`, realism check `--train-end 2015-12-31`).
- The test period 2019–2024 is run only after the choices are written in RESULTS.md, and then
  once. Don't add test-period variants or tune on test results without the user's explicit decision.
  (Phase 1, E4-E5, tested VAE-frozen, VAE-monthly and VAE-yearly; see README.)
- All models are treated alike: the same data (^SP500TR and AGG), periods, portfolios (20/80,
  50/50, 80/20), levels (99% and 95%) and backtest (violations, Kupiec, Christoffersen, ES vs
  realised loss), and every model only uses data known on the day before each forecast.
- All VAE variants use the same architecture, training rule (EPOCHS), seed, clipping, 10,000
  scenarios and monthly retraining (every 20 trading days). Only the one thing being tested changes.
- Every new VAE variant must pass the realism check (6 criteria) before it is backtested.
- Save results in the same format (`summary_table` CSVs), so everything can be combined in one table.
- Never overwrite or delete results. Each experiment writes to a new `results/<experiment>/`
  folder (`src/experiment.py`); E1-E4 files sit directly in `results/`.
- Log every experiment in RESULTS.md (date, what, key settings, commit, output files, main
  numbers), including failures. Commit the code before running, so the entry can cite the commit.
- The phase 2 plan (variants, fixed blend weight w = 0.5) is pre-registered in RESULTS.md, with
  amendments 1-5; follow the latest. No main model (amendment 3); the report's main text shows 8
  models (HS, Normal, GARCH-normal, GARCH-t, VAE-frozen, VAE-monthly, VAE-yearly, HS+VAE-monthly;
  amendment 4), plus the control HS+GARCH-t (amendment 5); the rest goes to an appendix; all 8 and
  the control run once on the holdout, after the go-ahead.
  A variant that fails the realism check is not a main result.

## Layout
- `src/` reusable code; `notebooks/` experiments; `results/` figures/tables; RESULTS.md experiment log.

## VaR/ES backtesting
- Every VaR model (baselines and future VAE/GAN) subclasses `VaRModel` in `src/var_models.py` and
  implements `forecast(history, weights, alphas) -> {alpha: (VaR, ES)}`: `history` = asset returns
  up to the day before, VaR/ES as positive losses. Scenario models use `var_es_from_scenarios`.
- `src/backtest.py:run_backtest` calls `forecast` once per test day in order (models may keep
  state, so use a fresh instance per run); Kupiec + Christoffersen tests, 99% and 95%.
- Portfolios (daily rebalanced) and the model list are in `src/run_backtests.py`.

## VAE
- `src/vae.py`: conditional VAE (Student-t decoder, free bits, 60-day summary features clipped to
  the training range), `ScenarioGenerator`, `fit_generator` (shared by all trainings), and the
  plug-ins `VAEVaR` ("VAE-frozen") and `RollingVAEVaR` ("VAE-monthly"/"VAE-yearly", EPOCHS = 77).
  Design rationale is in its docstring. Use these names in all tables and plots.
- Phase 2 order: `python -m src.vae_realism --experiment <name>/realism` (trains on 2004-2015; gate: 6
  pass criteria fixed in advance) -> `python -m src.run_backtests --experiment <name>/backtest
  --period validation --models <set> --portfolio all`. Training is deterministic (seed 42, 1 CPU
  thread). Phase 1 used `python -m src.train_vae` and the git-ignored checkpoint `checkpoints/vae.pt`
  (^GSPC data, weights checksum 2e7e6b527cd6).
- Make model choices on fit 2004-2015 / validation 2016-2018 only, never on test-period results.

## Conventions
- Environment: conda, `environment.yml` (env name `ind310`). Add new packages there.
- Use simple returns (not log returns); fix random seeds for reproducibility.
- Keep logic in `src/` and call it from notebooks; keep notebooks readable.
- Do not commit data, checkpoints or `.env`.
