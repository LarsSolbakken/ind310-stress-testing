"""Combine the validation backtests of phase 2 (E6-E11) into one table and apply the main-model rule.

  python -m src.collect_results --experiment E12_val_summary

Every experiment saved its tables in the same format (results/<experiment>/backtest/var_backtest_<p>.csv).
E6 gives the baselines and VAE-monthly; each later experiment adds its new variant. Rows that appear in
several experiments (e.g. VAE-monthly) must be identical to E6, which is checked. An experiment
without a backtest folder (its VAE failed the realism check, or it was not run) is listed as such.

The score column is Kupiec LR + Christoffersen LR summed over the 3 portfolios x 2 levels. E12 used it
to pick a main model on validation; amendment 1 in RESULTS.md moved that choice to the test period,
so --pick-main is off by default.
"""
import argparse

import pandas as pd

from src.experiment import RESULTS_DIR, experiment_dir

PORTFOLIOS = ["20-80", "50-50", "80-20"]
SOURCES = {  # experiment folder -> models it contributes (None = all)
    "E6_val_reference": None,
    "E7_val_blend": ["HS+VAE-monthly"],
    "E8_val_vix": ["VAE-VIX"],
    "E9_val_longvol": ["VAE-longvol"],
    "E10_val_vix_longvol": ["VAE-VIX-longvol"],
    "E11_val_blend_vix_longvol": ["HS+VAE-VIX-longvol"],
    "E13_val_blend_vix": ["HS+VAE-VIX"],
    "E14_val_vol120": ["VAE-vol120"],
}
BASELINES = ["Historical sim.", "Normal", "GARCH-normal", "GARCH-t"]


def load(experiment):
    folder = RESULTS_DIR / experiment / "backtest"
    if not folder.exists():
        return None
    return pd.concat({p: pd.read_csv(folder / f"var_backtest_{p}.csv") for p in PORTFOLIOS},
                     names=["Portfolio"]).reset_index(0).assign(Experiment=experiment.split("_")[0])


def realism(experiment):
    if experiment == "E6_val_reference":
        return "6/6"  # E6 predates realism_criteria.csv; see RESULTS.md
    path = RESULTS_DIR / experiment / "realism" / "realism_criteria.csv"
    if path.exists():
        passed = pd.read_csv(path)["passed"]
        return f"{passed.sum()}/{len(passed)}" + ("" if passed.all() else ", failed: not backtested")
    return "none (no new VAE)" if (RESULTS_DIR / experiment / "backtest").exists() else "not run"


def mark(row):
    return (f"{row['Violations']} (K {'✓' if row['Kupiec'] == 'pass' else '✗'}, "
            f"C {'✓' if row['Christoffersen'] == 'pass' else '✗'})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, help="name of the new results folder, e.g. E12_val_summary")
    parser.add_argument("--pick-main", action="store_true", help="apply the E12 main-model rule on validation")
    args = parser.parse_args()
    out = experiment_dir(args.experiment)

    reference, rows, status, missing = load("E6_val_reference"), [], {}, []
    key = ["Portfolio", "Level", "Model"]
    for experiment, models in SOURCES.items():
        table = load(experiment)
        status[experiment] = realism(experiment)
        if table is None:
            print(f"{experiment}: no backtest (realism: {status[experiment]})")
            missing.append((experiment.split("_")[0], models[0]))
            continue
        shared = table.merge(reference, on=key, suffixes=("", "_E6"))  # rows also in E6 must match it exactly
        for col in ["Violations", "Avg VaR", "Avg ES", "Kupiec LR", "Christoffersen LR"]:
            if (shared[col] - shared[f"{col}_E6"]).abs().max() > 1e-12:
                raise ValueError(f"{experiment}: {col} differs from E6 for a model in both")
        print(f"{experiment}: {len(shared) // 6} model(s) identical to E6, realism {status[experiment]}")
        rows.append(table if models is None else table[table["Model"].isin(models)])
    full = pd.concat(rows, ignore_index=True)
    full["Kupiec + Christoffersen LR"] = full["Kupiec LR"] + full["Christoffersen LR"]
    full["Realism"] = full["Experiment"].map({e.split("_")[0]: r for e, r in status.items()})
    full.loc[full["Model"].isin(BASELINES), "Realism"] = "-"

    wide = full.assign(Cell=full.apply(mark, axis=1)).pivot_table(
        index=["Experiment", "Model"], columns=["Level", "Portfolio"], values="Cell", aggfunc="first", sort=False)
    wide.columns = [f"{level} {portfolio}" for level, portfolio in wide.columns]
    per_model = full.groupby(["Experiment", "Model"], sort=False)
    wide["ES 99% / loss (50-50)"] = per_model.apply(
        lambda d: "{:.2%} / {:.2%}".format(*d.loc[(d["Level"] == "99%") & (d["Portfolio"] == "50-50"),
                                                   ["Avg ES", "Avg loss when violated"]].iloc[0]))
    wide["Kupiec + Christoffersen LR (sum of 6)"] = per_model["Kupiec + Christoffersen LR"].sum().round(1)
    wide["Realism"] = per_model["Realism"].first()

    candidates = wide.drop(index=[m for m in wide.index if m[1] in BASELINES])
    main_model = candidates["Kupiec + Christoffersen LR (sum of 6)"].idxmin()
    wide = wide.astype(object)  # so rows without a backtest can hold "-"
    for experiment, model in missing:  # variants without a backtest stay in the table, marked as such
        wide.loc[(experiment, model), :] = "-"
        wide.loc[(experiment, model), "Realism"] = next(r for e, r in status.items() if e.startswith(experiment + "_"))

    out.mkdir(parents=True)
    full.to_csv(out / "validation_table.csv", index=False)
    wide.to_csv(out / "validation_overview.csv")
    if args.pick_main:
        pd.Series({"experiment": main_model[0], "model": main_model[1],
                   "score": candidates.loc[main_model, "Kupiec + Christoffersen LR (sum of 6)"]}).to_csv(
            out / "main_model.csv", header=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(wide.to_string())
    if args.pick_main:
        print(f"\nMain model by the E12 rule: {main_model[1]} ({main_model[0]})")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
