"""Парний аналіз перенесення і повторного навчання для повної партії."""
import pandas as pd
import numpy as np
from check_batch import prior
from distribution_sim import OUT, KEY, LAWS

BASE = OUT.parent / "full_batch"
G = ["budget", "plan", "margin"]
ID = G + ["split", *KEY[3:]]
SCENARIOS = [("uniform", "baseline")] + [(law, test) for law in LAWS
                                        for test in ("transfer", "refit")]


def load_controls():
    # Ті самі 100 зерен для всіх законів та всіх варіантів рішень.
    u = pd.concat([prior(), pd.read_csv(BASE / "additional_runs.csv"),
                   pd.read_csv(BASE / "daily_runs.csv")]).drop_duplicates()
    u = u.rename(columns={"cost": "cost_uah", "minimum": "minimum_full_day_tons",
                          "hours": "loading_hours"}).assign(law="uniform")
    cols = ["law", *KEY, "seed", "cost_uah", "minimum_full_day_tons", "loading_hours"]
    raw = pd.concat([u[cols], pd.read_csv(OUT / "control.csv")[cols]], ignore_index=True)
    assert not raw.duplicated(["law", *KEY, "seed"]).any()
    assert set(raw.seed) == set(range(81000, 81100))
    assert raw.groupby(["law", *KEY]).size().eq(100).all()
    return raw


def choices(law, test):
    # Навіть для перенесення прямий відбір залишається тим самим:
    # він спирається на початкові дані, не знаючи про новий розподіл.
    data = pd.read_csv(OUT / f"{law}.csv" if test == "refit" else BASE / "choices.csv")
    assert len(data) == 21840 and not data.duplicated(ID + ["method"]).any()
    assert data[KEY].notna().all().all()
    return data


def main():
    raw = load_controls()
    rows = []
    for law, test in SCENARIOS:
        runs = raw[raw.law == law]
        # Порушення хоча б за одну повну добу робить увесь прогін невдалим.
        # Для порівнянності вартість включає також невдалі прогони без штрафів.
        stats = pd.concat([runs.assign(fail=runs.minimum_full_day_tons < plan).groupby(KEY).agg(
            cost=("cost_uah", "mean"), hours=("loading_hours", "mean"), misses=("fail", "sum")
        ).reset_index().assign(plan=plan) for plan in (3000, 4000)])
        data = choices(law, test).merge(stats, on=KEY + ["plan"], validate="m:1")
        assert len(data) == 21840
        data["risk"] = data.misses > 0
        data["config"] = data[KEY[:3]].astype(int).astype(str).agg("_".join, axis=1)
        pair = data.pivot(index=ID, columns="method", values="cost")
        pair["saving"] = pair.direct - pair.RF
        for field in ("config", "risk", "misses", "hours"):
            pair = pair.join(data.pivot(index=ID, columns="method", values=field).add_prefix(field+"_"))
        if test == "baseline":
            base = pair.copy()
        pair["changed"] = pair.config_RF != base.config_RF
        pair["RF_delta"] = pair.RF - base.RF
        pair["saving_delta"] = pair.saving - base.saving
        if test == "transfer":
            assert not pair.changed.any()
            transfer = pair.copy()
        # За одного нового середовища додатне значення показує економію
        # від повторного навчання порівняно з перенесенням старих рекомендацій.
        pair["refit_gain"] = transfer.RF - pair.RF if test == "refit" else np.nan
        rows.append(pair.reset_index().assign(law=law, experiment=test))

    all_pairs = pd.concat(rows, ignore_index=True)
    for file, keys in [("summary", G), ("by_split", G + ["split"]),
                       ("by_condition", G + KEY[3:])]:
        result = all_pairs.groupby([*keys, "law", "experiment"]).agg(
            decisions=("saving", "size"), RF=("RF", "mean"), direct=("direct", "mean"),
            saving=("saving", "mean"), RF_delta=("RF_delta", "mean"),
            saving_delta=("saving_delta", "mean"), refit_gain=("refit_gain", "mean"),
            changed=("changed", "sum"), risk_RF=("risk_RF", "sum"),
            risk_direct=("risk_direct", "sum"), misses_RF=("misses_RF", "sum"),
            misses_direct=("misses_direct", "sum"), hours_RF=("hours_RF", "mean"),
            hours_direct=("hours_direct", "mean")).reset_index()
        if file == "summary":
            ref = pd.read_csv(BASE / "within_batch.csv").set_index(G).sort_index()
            actual = result.query("law == 'uniform'").set_index(G).sort_index()
            for field in ["RF", "direct", "saving", "risk_RF", "risk_direct"]:
                np.testing.assert_allclose(ref[field], actual[field], atol=.000001, rtol=0)
        result.to_csv(OUT / (file+".csv"), index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
