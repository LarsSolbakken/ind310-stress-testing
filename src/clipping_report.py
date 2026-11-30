"""Which condition features were clipped for VAE-monthly in the test run (E16), and a figure of the
two clipped most often.

  python -m src.clipping_report --out R1_report_figures

No model is trained or run. The clipping range of each retraining is the min and max of the condition
features over its training data, standardized with that data's mean and std (as in fit_generator), so
it is recomputed here from the data and the retraining dates in E16's vae_fits.csv. The days found are
checked against E16's vae_clipped_days.csv. New files go into results/<out>/; existing files are never
overwritten: the script stops if the figure exists, and if the count tables exist it checks that the
recount is identical instead of writing them again.
"""
import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_data
from src.experiment import RESULTS_DIR
from src.vae import CORR_HORIZONS, VOL_HORIZONS, WINDOW, condition_features, make_samples

SOURCE = RESULTS_DIR / "E16_test" / "backtest"
MODEL = "VAE-monthly"
REFIT_EVERY = 20
FIGURE = "clipping_vae_monthly_test_v3.png"  # v1 (labels on the dashed lines) and v2 (no 2019 label) are kept
INK, MUTED, GRID, SURFACE, REAL = "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb", "#52514e"
CLIPPED = "#008300"  # VAE-monthly's colour: the marked days are VAE-monthly forecasts with clipped inputs


def feature_names(assets):
    names = [f"{h}-day volatility {a}" for h in VOL_HORIZONS for a in assets]
    names += [f"last-day return {a}" for a in assets] + [f"20-day return {a}" for a in assets]
    return names + [f"{h}-day correlation" for h in CORR_HORIZONS]


def to_natural(name, values, mean, std, assets):
    """Standardized feature -> natural units (volatility and returns in %, correlation as is)."""
    if "correlation" in name:
        return values
    j = assets.index(name.split()[-1])
    if "volatility" in name:
        return 100 * (np.exp(values) - 1e-6) * std[j]
    if "last-day" in name:
        return 100 * (values * std[j] + mean[j])
    return 100 * (values * np.sqrt(20) * std[j] + 20 * mean[j])  # 20-day return


def runs(dates, index):
    """Group dates into runs of consecutive trading days in `index`: 'first to last (n days)'."""
    pos = sorted(index.get_loc(d) for d in dates)
    groups, start = [], 0
    for i in range(1, len(pos) + 1):
        if i == len(pos) or pos[i] != pos[i - 1] + 1:
            groups.append(pos[start:i])
            start = i
    return [f"{index[g[0]].date()} to {index[g[-1]].date()} ({len(g)} days)" if len(g) > 1
            else f"{index[g[0]].date()} (1 day)" for g in groups]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="results folder for the new files, e.g. R1_report_figures")
    out = RESULTS_DIR / parser.parse_args().out
    files = [out / FIGURE, out / "clipping_vae_monthly_test_counts.csv", out / "clipping_vae_monthly_test_days.csv"]
    if files[0].exists():
        raise SystemExit(f"{files[0]} already exists; results are never overwritten.")

    train, test = load_data()
    r = pd.concat([train, test])
    assets, names = list(r.columns), feature_names(list(r.columns))
    fits = pd.read_csv(SOURCE / "vae_fits.csv")
    fits = fits[fits["model"] == MODEL].reset_index(drop=True)
    logged = set(pd.to_datetime(pd.read_csv(SOURCE / "vae_clipped_days.csv").query("model == @MODEL")["data_up_to"]))

    # Clipping range and standardization of every retraining (from its training data only).
    ranges = []
    for end in pd.to_datetime(fits["train_end"]):
        hist = r.loc[:end]
        mean, std = hist.mean().to_numpy(), hist.std().to_numpy()
        c, _ = make_samples((hist.to_numpy() - mean) / std)
        ranges.append((mean, std, c.min(axis=0), c.max(axis=0)))

    rows, natural = [], []
    first = r.index.get_loc(test.index[0])
    for k, day in enumerate(test.index):
        pos = first + k
        fit = k // REFIT_EVERY
        if r.index[pos - 1] != pd.Timestamp(fits.loc[fit, "train_end"]) and k % REFIT_EVERY == 0:
            raise ValueError(f"Retraining {fit + 1} does not end the day before {day.date()}")
        window = r.iloc[pos - WINDOW:pos].to_numpy()
        mean, std, c_min, c_max = ranges[fit]
        f = condition_features(((window - mean) / std)[None])[0]
        for i in np.where((f < c_min) | (f > c_max))[0]:
            rows.append({"forecast_day": day, "data_up_to": r.index[pos - 1], "feature": names[i],
                         "side": "below min" if f[i] < c_min[i] else "above max"})
        mean0, std0 = ranges[0][:2]  # 2004-2018 standardization for the figure
        natural.append(condition_features(((window - mean0) / std0)[None])[0])
    days = pd.DataFrame(rows, columns=["forecast_day", "data_up_to", "feature", "side"])

    found = set(days["data_up_to"])
    if found != logged:
        raise ValueError(f"Recount does not match E16: {len(found)} clipped days found, {len(logged)} logged")

    counts = []
    for name in names:
        d = days[days["feature"] == name]
        counts.append({"feature": name, "days clipped": d["forecast_day"].nunique(),
                       "below min": int((d["side"] == "below min").sum()), "above max": int((d["side"] == "above max").sum()),
                       "periods (forecast days)": "; ".join(runs(d["forecast_day"], test.index)) if len(d) else ""})
    counts = pd.DataFrame(counts)

    # Figure: the two features clipped most often, through the test period, in natural units.
    top = counts.sort_values("days clipped", ascending=False, kind="stable")["feature"].iloc[:2].tolist()
    natural = np.array(natural)
    mean0, std0, c_min0, c_max0 = ranges[0]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, facecolor=SURFACE)
    for ax, name in zip(axes, top):
        i = names.index(name)
        series = pd.Series(to_natural(name, natural[:, i], mean0, std0, assets), index=test.index)
        lo, hi = (to_natural(name, np.array([b]), mean0, std0, assets)[0] for b in (c_min0[i], c_max0[i]))
        marked = series[series.index.isin(days.loc[days["feature"] == name, "forecast_day"])]
        ax.set_facecolor(SURFACE)
        ax.plot(series.index, series, color=REAL, lw=1)
        ax.set_xlim(pd.Timestamp(f"{series.index[0].year}-01-01"), series.index[-1])  # so the first year is labelled
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for value, label in ((hi, "max 2004-2018"), (lo, "min 2004-2018")):
            ax.axhline(value, color=MUTED, lw=1, ls="--")
            ax.text(1.01, value, label, transform=ax.get_yaxis_transform(), color=MUTED, fontsize=8,
                    va="center", ha="left", clip_on=False)  # right of the plot, not on the line
        ax.plot(marked.index, marked, "o", color=CLIPPED, ms=4, mec=SURFACE, mew=0.8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        unit = "" if "correlation" in name else " (%)"
        n = counts.set_index("feature").loc[name, "days clipped"]
        ax.set_title(f"{name}{unit}: clipped on {n} of {len(test)} VAE-monthly forecasts", loc="left", color=INK, fontsize=10)
    fig.suptitle("VAE-monthly inputs outside the training range, test period 2019-2024\n"
                 "Line: input on each forecast day (data up to the day before). Dashed: min and max in 2004-2018. "
                 "Dots: forecasts where VAE-monthly clipped this input.",
                 x=0.01, y=1 - 0.08 / fig.get_figheight(), ha="left", va="top", color=INK, fontsize=10)
    fig.tight_layout()
    fig.subplots_adjust(right=0.87)  # room for the min/max labels

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / FIGURE, dpi=150)
    plt.close(fig)
    for table, path in ((counts, files[1]), (days, files[2])):
        if path.exists():  # written by an earlier run: the recount must be identical
            if not path.read_text() == table.to_csv(index=False):
                raise ValueError(f"{path.name} exists and differs from this recount")
            print(f"{path.name} exists and is identical to this recount (not rewritten)")
        else:
            table.to_csv(path, index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 200):
        print(counts.to_string(index=False))
    print(f"\n{len(found)} clipped forecasts (matches E16: {len(logged)}); figure: {top}")
    print(f"Saved {FIGURE} in {out}")


if __name__ == "__main__":
    main()
