"""Figures for the report, made from saved backtest forecasts (no model is re-run).

  python -m src.report_figures --experiment R2_report_figures

Each figure picks models from earlier experiments' var_forecasts_<portfolio>.csv and draws them with
plot_backtest (same style and fixed model colours as the backtest figures). Results go to a new
folder results/<experiment>/; nothing is overwritten.
"""
import argparse

import pandas as pd

from src.backtest import level, plot_backtest
from src.experiment import RESULTS_DIR, experiment_dir

TEST = "E16_test/backtest"
FIGURES = {  # file name -> what to draw
    # R1 drew var_backtest_test_50-50_99.png (both blends red); from R2 on, HS+GARCH-t has its own colour.
    "var_backtest_test_50-50_99_v2.png": dict(
        portfolio="50-50", alpha=0.01, period="test 2019-01-02 to 2024-12-31",
        models={"Historical sim.": TEST, "GARCH-t": TEST, "VAE-monthly": TEST, "HS+VAE-monthly": TEST,
                "HS+GARCH-t": "E18_test_control/backtest"}),
}


def load(models, portfolio, alpha):
    """{model: DataFrame with ret, var_L, viol_L} from each model's source experiment."""
    L, out = level(alpha), {}
    for name, source in models.items():
        fc = pd.read_csv(RESULTS_DIR / source / f"var_forecasts_{portfolio}.csv", parse_dates=["date"])
        out[name] = fc[fc["model"] == name].set_index("date")[["ret", f"var_{L}", f"viol_{L}"]]
    first = next(iter(out.values()))["ret"]
    if not all(df["ret"].equals(first) for df in out.values()):  # all sources must be the same days and returns
        raise ValueError("The sources do not have identical realised returns")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, help="new results folder, e.g. R1_report_figures")
    out = experiment_dir(parser.parse_args().experiment)

    figures = {file: (load(f["models"], f["portfolio"], f["alpha"]), f) for file, f in FIGURES.items()}
    out.mkdir(parents=True)
    weights = {"20-80": "20% SP500, 80% BONDS", "50-50": "50% SP500, 50% BONDS", "80-20": "80% SP500, 20% BONDS"}
    for file, (results, f) in figures.items():
        L = level(f["alpha"])
        plot_backtest(results, f["alpha"], out / file,
                      title=f"1-day VaR {L}% backtest, {f['period']}, {weights[f['portfolio']]}")
        print(f"{file}: " + ", ".join(f"{m} {int(df[f'viol_{L}'].sum())}" for m, df in results.items()))
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
