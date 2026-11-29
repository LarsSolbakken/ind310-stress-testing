"""Backtest VaR/ES models on the validation period (development) or the test period (once).

  python -m src.run_backtests --experiment E6_name --period validation --models reference --portfolio all

--period validation : forecasts for 2016-2018; only data up to 2018-12-31 is passed in, so the test
                      period cannot be used by accident. The rolling VAEs start from data up to 2015.
--period test       : forecasts for 2019-2024 (run only after the choices are written in RESULTS.md).
--period holdout    : forecasts from 2025-01-01 to the latest day (the one final run, RESULTS.md).
--models            : a model set from MODEL_SETS.
Results go to a new folder results/<experiment>/; the script stops if that folder already exists,
because results are never overwritten. Log every run in RESULTS.md.
"""
import argparse

import pandas as pd

from src.backtest import level, plot_backtest, run_backtest, summary_table
from src.data import VAL_START, load_data, load_holdout
from src.experiment import experiment_dir
from src.portfolio import make_weights
from src.vae import VARIANTS, RollingVAEVaR, VAEVaR, fit_generator
from src.var_models import BlendVaR, GarchVaR, HistoricalSimulation, NormalVaR

PORTFOLIOS = {
    "50-50": make_weights(SP500=0.5, BONDS=0.5),
    "20-80": make_weights(SP500=0.2, BONDS=0.8),
    "80-20": make_weights(SP500=0.8, BONDS=0.2),
}
ALPHAS = (0.01, 0.05)  # 99% and 95%


def baselines():
    return [
        HistoricalSimulation(window=500),
        NormalVaR(window=500),
        GarchVaR(dist="normal", window=1000, refit_every=20),
        GarchVaR(dist="t", window=1000, refit_every=20),
    ]


def vae(name):
    """A phase 2 VAE variant: retrained monthly (every 20 trading days), see VARIANTS in src/vae.py."""
    return RollingVAEVaR(refit_every=20, name=name, **VARIANTS[name])


def blend(name, w=0.5):
    """w * historical simulation + (1 - w) * the VAE variant `name`; w = 0.5 is the main version."""
    label = f"HS+{name}" if w == 0.5 else f"HS+{name} (w={w})"
    return BlendVaR(HistoricalSimulation(window=500), vae(name), w, label)


def frozen_vae():
    """VAE-frozen: trained once on 2004-2018 (the model the test period started with), never updated."""
    model = VAEVaR(path=None, name="VAE-frozen")
    model.generator = fit_generator(load_data()[0])
    return model


# Each entry makes fresh instances (GARCH and the rolling VAEs keep state between days).
# Each phase 2 set also contains what the new variant is compared with (rows that must equal E6).
# (E4/E5 also had VAE-frozen and VAE-yearly; they are reproducible from commit 02ab62a.)
MODEL_SETS = {
    "reference": lambda: [*baselines(), vae("VAE-monthly")],
    "blend": lambda: [HistoricalSimulation(window=500), vae("VAE-monthly"), blend("VAE-monthly")],
    "vix": lambda: [vae("VAE-monthly"), vae("VAE-VIX")],
    "longvol": lambda: [vae("VAE-monthly"), vae("VAE-longvol")],
    "vix-longvol": lambda: [vae("VAE-monthly"), vae("VAE-VIX-longvol")],
    "blend-vix-longvol": lambda: [HistoricalSimulation(window=500), vae("VAE-VIX-longvol"), blend("VAE-VIX-longvol")],
    "blend-vix": lambda: [HistoricalSimulation(window=500), vae("VAE-VIX"), blend("VAE-VIX")],
    "vol120": lambda: [vae("VAE-monthly"), vae("VAE-vol120")],
    # The one test run (RESULTS.md, amendments 1 and 2). VAE-frozen and VAE-yearly (phase 1 designs on
    # the new data) and the w = 0.25 / 0.75 blends are comparisons, not main-model candidates.
    "test": lambda: [
        *baselines(),
        vae("VAE-monthly"), vae("VAE-VIX"), vae("VAE-vol120"),
        blend("VAE-monthly"), blend("VAE-VIX"),
        *[blend(name, w) for name in ("VAE-monthly", "VAE-VIX") for w in (0.25, 0.75)],
        RollingVAEVaR(refit_every=10**9, name="VAE-frozen"),  # trained once, on data up to the day before the first forecast
        RollingVAEVaR(refit_every=252, name="VAE-yearly"),
    ],
    # Amendment 5 control: does the blend's gain come from the VAE, or from mixing a fast and a slow model?
    "control": lambda: [
        HistoricalSimulation(window=500),
        GarchVaR(dist="t", window=1000, refit_every=20),
        BlendVaR(HistoricalSimulation(window=500), GarchVaR(dist="t", window=1000, refit_every=20), 0.5, "HS+GARCH-t"),
    ],
    # The one holdout run: the 8 main-text models and the control (RESULTS.md, amendments 4-5), with the
    # same settings as in the test run. VAE-monthly and VAE-yearly start with a training on all data up
    # to the day before the first holdout forecast and then retrain every 20 / 252 forecasts.
    "holdout": lambda: [
        *baselines(),
        frozen_vae(), vae("VAE-monthly"), RollingVAEVaR(refit_every=252, name="VAE-yearly"),
        blend("VAE-monthly"),
        BlendVaR(HistoricalSimulation(window=500), GarchVaR(dist="t", window=1000, refit_every=20), 0.5, "HS+GARCH-t"),
    ],
}


def print_table(table):
    show = table[["Violations", "Expected", "Rate", "Avg VaR", "Avg ES", "Avg loss when violated",
                  "Kupiec p", "Kupiec", "Christoffersen p", "Christoffersen"]].copy()
    for col in ["Rate", "Avg VaR", "Avg ES", "Avg loss when violated"]:
        show[col] = show[col].map("{:.2%}".format)
    if "Rate CI low" in table:
        show.insert(3, "Rate 95% CI", [f"{lo:.2%}-{hi:.2%}" for lo, hi in zip(table["Rate CI low"], table["Rate CI high"])])
    for col in ["Kupiec p", "Christoffersen p"]:
        show[col] = show[col].map("{:.3f}".format)
    show["Expected"] = show["Expected"].map("{:.1f}".format)
    print(show.to_string())


def run(models, weights, asset_returns, start):
    results = {}
    for model in models:
        print(f"  {model.name} ...", flush=True)
        results[model.name] = run_backtest(model, asset_returns, weights, start, ALPHAS)
    return models, results


def save(out, name, weights, results, period_text):
    table = summary_table(results, ALPHAS)
    table.to_csv(out / f"var_backtest_{name}.csv")
    pd.concat(results, names=["model", "date"]).to_csv(out / f"var_forecasts_{name}.csv")
    weights_text = ", ".join(f"{w:.0%} {asset}" for asset, w in weights.items())
    for a in ALPHAS:
        plot_backtest(results, a, out / f"var_backtest_{name}_{level(a)}.png",
                      title=f"1-day VaR {level(a)}% backtest, {period_text}, {weights_text}")
    print(f"\nPortfolio {name}:")
    print_table(table)


def save_vae_logs(out, models):
    """When each rolling VAE was retrained, and which forecasts had clipped inputs
    (data_up_to = last day of data used; the forecast is for the next trading day)."""
    fits = [dict(model=m.name, fit=i + 1, **f) for m in models for i, f in enumerate(getattr(m, "fits", []))]
    clipped = [dict(model=m.name, data_up_to=d.date()) for m in models for d in getattr(m, "clipped_days", [])]
    pd.DataFrame(fits).to_csv(out / "vae_fits.csv", index=False)
    pd.DataFrame(clipped, columns=["model", "data_up_to"]).to_csv(out / "vae_clipped_days.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, help="name of the new results folder, e.g. E6_name")
    parser.add_argument("--period", required=True, choices=["validation", "test", "holdout"])
    parser.add_argument("--models", required=True, choices=list(MODEL_SETS))
    parser.add_argument("--portfolio", default="50-50", choices=[*PORTFOLIOS, "all"])
    args = parser.parse_args()
    out = experiment_dir(args.experiment)  # stops if it already exists

    train, test = load_data()
    if args.period == "validation":
        asset_returns, start = train, train.index[train.index.searchsorted(pd.Timestamp(VAL_START))]
    elif args.period == "test":
        asset_returns, start = pd.concat([train, test]), test.index[0]
    else:
        holdout = load_holdout()
        asset_returns, start = pd.concat([train, test, holdout]), holdout.index[0]
    period_text = f"{args.period} {start.date()} to {asset_returns.index[-1].date()}"
    names = list(PORTFOLIOS) if args.portfolio == "all" else [args.portfolio]
    runs = {}
    for name in names:
        print(f"\nPortfolio {name} ({period_text}):", flush=True)
        runs[name] = run(MODEL_SETS[args.models](), PORTFOLIOS[name], asset_returns, start)

    out.mkdir(parents=True)  # only now, so a crashed run leaves nothing behind
    for name, (_, results) in runs.items():
        save(out, name, PORTFOLIOS[name], results, period_text)
    save_vae_logs(out, runs[names[-1]][0])  # the same for every portfolio
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
