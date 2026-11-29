"""Judge the pre-registered holdout checks (RESULTS.md, "Holdout checks") on the holdout run.

  python -m src.holdout_checks --holdout E19_holdout/backtest --experiment E19_holdout/checks

Each check is judged per portfolio at the 95% level (check 6 at 99%): confirmed = all 3 portfolios,
partly = 1-2, not confirmed = 0. Test-period references come from E16 and E18. At 99% only clear
deviations are interpreted: the Kupiec rejections are listed.
"""
import argparse

import pandas as pd

from src.backtest import rate_interval
from src.collect_results import PORTFOLIOS
from src.experiment import RESULTS_DIR, experiment_dir

TEST_SOURCES = ["E16_test/backtest", "E18_test_control/backtest"]
FAST = {"HS+GARCH-t": "GARCH-t", "HS+VAE-monthly": "VAE-monthly"}  # blend -> its fast part
BLENDS = list(FAST)


def tables(folder, portfolio):
    return pd.read_csv(RESULTS_DIR / folder / f"var_backtest_{portfolio}.csv").set_index(["Level", "Model"])


def forecasts(folder, portfolio):
    return pd.read_csv(RESULTS_DIR / folder / f"var_forecasts_{portfolio}.csv", parse_dates=["date"])


def judge(passed):
    k = sum(passed.values())
    return "confirmed" if k == len(passed) else "partly" if k else "not confirmed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", required=True, help="holdout backtest folder, e.g. E19_holdout/backtest")
    parser.add_argument("--experiment", required=True, help="new results folder, e.g. E19_holdout/checks")
    args = parser.parse_args()
    out = experiment_dir(args.experiment)

    rows, kupiec_99 = [], []
    for p in PORTFOLIOS:
        h = tables(args.holdout, p)
        t = pd.concat([tables(src, p) for src in TEST_SOURCES])
        t = t[~t.index.duplicated()]
        v = h.loc["95%", "Violations"]
        n = int(h.loc[("95%", "VAE-monthly"), "Days"])
        f95 = forecasts(args.holdout, p).pivot(index="date", columns="model", values="viol_95")
        f99 = forecasts(args.holdout, p).pivot(index="date", columns="model", values="viol_99")
        fc99 = forecasts(args.holdout, p).set_index(["model", "date"])

        c1 = all(v[b] < v[m] for b in BLENDS for m in ("GARCH-t", "VAE-monthly"))
        c2 = all(v[m] > n * 0.05 for m in ("GARCH-t", "VAE-frozen", "VAE-monthly", "VAE-yearly"))
        a, b = v["HS+VAE-monthly"], v["HS+GARCH-t"]
        inside = all(n * rate_interval(y, n)[0] <= x <= n * rate_interval(y, n)[1] for x, y in ((a, b), (b, a)))
        shared = int((f95["HS+VAE-monthly"] & f95["HS+GARCH-t"]).sum())
        share = shared / min(a, b) if min(a, b) else float("nan")
        c3 = inside and share >= 2 / 3
        c4 = v["VAE-monthly"] <= v["VAE-frozen"]
        hs_var, hs_var_test = h.loc[("95%", "Historical sim."), "Avg VaR"], t.loc[("95%", "Historical sim."), "Avg VaR"]
        tv = t.loc["95%", "Violations"]
        adv = {bl: (v[FAST[bl]] - v[bl]) / v[FAST[bl]] for bl in BLENDS}
        adv_test = {bl: (tv[FAST[bl]] - tv[bl]) / tv[FAST[bl]] for bl in BLENDS}
        c5 = hs_var < hs_var_test and all(adv[bl] < adv_test[bl] for bl in BLENDS)
        viol = fc99.loc["VAE-monthly"]
        viol = viol[viol["viol_99"]]
        es, loss = viol["es_99"].mean(), -viol["ret"].mean()
        gap = abs(es - loss) / loss if len(viol) else float("nan")
        c6 = bool(len(viol)) and gap <= 0.10

        rows.append({
            "Portfolio": p, "Days": n, "Expected 95%": n * 0.05,
            "1 blends < GARCH-t and VAE-monthly": c1, "2 GARCH-t and VAEs > expected": c2,
            "3 blends alike": c3, "4 VAE-monthly <= VAE-frozen": c4, "5 HS lower, blends less help": c5,
            "6 VAE-monthly ES within 10% (99%)": c6,
            "3: counts inside each other's CI": inside, "3: shared days": shared, "3: share of smaller": share,
            "5a: HS avg VaR 95% holdout": hs_var, "5a: HS avg VaR 95% test": hs_var_test,
            **{f"5b: advantage {bl} holdout": adv[bl] for bl in BLENDS},
            **{f"5b: advantage {bl} test": adv_test[bl] for bl in BLENDS},
            "6: VAE-monthly 99% violations": len(viol), "6: avg ES on violation days": es,
            "6: avg loss on violation days": loss, "6: relative gap": gap,
        })
        rejected = h.loc["99%"]
        kupiec_99 += [dict(Portfolio=p, Model=m, Violations=int(r["Violations"]), **{"Kupiec p": r["Kupiec p"]})
                      for m, r in rejected.iterrows() if r["Kupiec"] == "reject"]

    detail = pd.DataFrame(rows).set_index("Portfolio")
    checks = [c for c in detail.columns if c[0].isdigit() and c[1] == " "]
    verdicts = pd.DataFrame({"Check": checks,
                             **{p: [bool(detail.loc[p, c]) for c in checks] for p in PORTFOLIOS},
                             "Verdict": [judge({p: bool(detail.loc[p, c]) for p in PORTFOLIOS}) for c in checks]})

    out.mkdir(parents=True)
    detail.T.to_csv(out / "holdout_check_details.csv")
    verdicts.to_csv(out / "holdout_checks.csv", index=False)
    pd.DataFrame(kupiec_99, columns=["Portfolio", "Model", "Violations", "Kupiec p"]).to_csv(
        out / "kupiec_rejections_99.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(verdicts.to_string(index=False), "\n")
        print(detail.T.to_string(), "\n")
        print("Kupiec rejections at 99% (clear deviations):", kupiec_99 or "none")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
