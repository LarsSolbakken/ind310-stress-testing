"""Pick the main model on the test period (RESULTS.md, amendments 1 and 2) and make the test table.

  python -m src.pick_main --source E16_test/backtest --experiment E16_test/main_model

Rule: the lowest Kupiec LR + Christoffersen LR, summed over the 3 portfolios x 2 levels, among
CANDIDATES (the VAE variants and w = 0.5 blends that passed the realism check). Written before the
test run. Baselines, VAE-frozen, VAE-yearly and the w = 0.25 / 0.75 blends are reported, not candidates.
"""
import argparse

import pandas as pd

from src.collect_results import PORTFOLIOS, mark
from src.experiment import RESULTS_DIR, experiment_dir

CANDIDATES = ["VAE-monthly", "VAE-VIX", "VAE-vol120", "HS+VAE-monthly", "HS+VAE-VIX"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="backtest folder in results/, e.g. E16_test/backtest")
    parser.add_argument("--experiment", required=True, help="new results folder, e.g. E16_test/main_model")
    args = parser.parse_args()
    out = experiment_dir(args.experiment)

    folder = RESULTS_DIR / args.source
    full = pd.concat({p: pd.read_csv(folder / f"var_backtest_{p}.csv") for p in PORTFOLIOS},
                     names=["Portfolio"]).reset_index(0)
    full["Kupiec + Christoffersen LR"] = full["Kupiec LR"] + full["Christoffersen LR"]
    models = list(dict.fromkeys(full["Model"]))  # run order
    missing = set(CANDIDATES) - set(models)
    if missing:
        raise ValueError(f"Candidates missing from {folder}: {missing}")

    wide = full.assign(Cell=full.apply(mark, axis=1)).pivot_table(
        index="Model", columns=["Level", "Portfolio"], values="Cell", aggfunc="first").reindex(models)
    wide.columns = [f"{level} {portfolio}" for level, portfolio in wide.columns]
    per_model = full.groupby("Model")
    wide["ES 99% / loss (50-50)"] = per_model.apply(
        lambda d: "{:.2%} / {:.2%}".format(*d.loc[(d["Level"] == "99%") & (d["Portfolio"] == "50-50"),
                                                   ["Avg ES", "Avg loss when violated"]].iloc[0]))
    wide["Kupiec + Christoffersen LR (sum of 6)"] = per_model["Kupiec + Christoffersen LR"].sum().round(1)
    wide["Candidate"] = ["yes" if m in CANDIDATES else "no" for m in wide.index]
    main_model = wide.loc[CANDIDATES, "Kupiec + Christoffersen LR (sum of 6)"].idxmin()

    out.mkdir(parents=True)
    full.to_csv(out / "test_table.csv", index=False)
    wide.to_csv(out / "test_overview.csv")
    pd.Series({"model": main_model, "score": wide.loc[main_model, "Kupiec + Christoffersen LR (sum of 6)"]}).to_csv(
        out / "main_model.csv", header=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(wide.to_string())
    print(f"\nMain model (amendment 1 rule, test period): {main_model}")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
