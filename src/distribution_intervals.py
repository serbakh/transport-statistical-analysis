"""Інтервали економії та її зміни при заміні закону тривалості операцій."""
import numpy as np
import pandas as pd
from report_distributions import OUT, G, ID, KEY, SCENARIOS, load_controls, choices


def main():
    # Спільні ваги зберігають вкладеність поділів і парність контрольних зерен
    # між сценаріями. Для повної сітки змінюються лише контрольні зерна.
    rng = np.random.default_rng(20261215)
    n = 20000
    w = rng.multinomial(30, np.full(30, 1/30), size=n) / 30
    v = rng.multinomial(100, np.full(100, .01), size=n) / 100
    raw = load_controls()
    records, deviations = [], []
    summary = pd.read_csv(OUT / "summary.csv").set_index(["law", "experiment", *G])
    baseline = {}
    for law, test in SCENARIOS:
        costs = raw[raw.law == law].pivot(index=KEY, columns="seed", values="cost_uah")
        selected = choices(law, test).sort_values(ID)
        for g, block in selected.groupby(G):
            def matrix(method):
                ids = pd.MultiIndex.from_frame(block[block.method == method][KEY])
                # Кожний елемент є середнім за 12 фіксованими умовами.
                return costs.reindex(ids).to_numpy().reshape(-1, 12, 100).mean(axis=1)
            rf = matrix("RF")
            saving = matrix("direct") - rf
            if test == "baseline":
                baseline[g] = saving, rf
            tests = {"saving": saving}
            if test != "baseline":
                tests["saving_delta"] = saving - baseline[g][0]
                tests["RF_delta"] = rf - baseline[g][1]
            for metric, x in tests.items():
                estimate = x.mean()
                assert abs(estimate-summary.loc[(law, test, *g), metric]) < 1e-5
                if len(x) == 1:
                    samples = v @ x[0]
                else:
                    samples = np.concatenate([((w[j:j+1000] @ x)*v[j:j+1000]).sum(axis=1)
                                              for j in range(0, n, 1000)])
                se = samples.std(ddof=1)
                # Якщо рішення ідентичні, не формуємо статистичний тест для
                # детермінованої нульової різниці на всіх спостереженнях.
                if se > 1e-8:
                    deviations.append(np.abs(samples-estimate)/se)
                records.append([law, test, *g, metric, estimate, se])
    # Єдина критична межа охоплює всі розглянуті контрасти одночасно.
    limit = np.quantile(np.max(deviations, axis=0), .95)
    report = pd.DataFrame(records, columns=["law", "experiment", *G, "metric", "estimate", "se"])
    half = limit * report.se.where(report.se > 1e-8)
    report["lower"] = report.estimate - half
    report["upper"] = report.estimate + half
    report.to_csv(OUT / "intervals.csv", index=False, float_format="%.6f")
    print("Критична межа", limit, "кількість невироджених контрастів", len(deviations))


if __name__ == "__main__":
    main()
