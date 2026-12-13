"""Парне зіставлення двох постановок задачі на спільних контрольних прогонах."""
import pandas as pd
from check_batch import KEY, OUT, prior

GROUP = ["budget", "plan", "margin", "method"]
PAIR = GROUP + ["split", *KEY[3:]]


def main():
    raw = pd.concat([prior(), pd.read_csv(OUT / "additional_runs.csv"),
                     pd.read_csv(OUT / "daily_runs.csv")], ignore_index=True).drop_duplicates()
    assert not raw.duplicated(KEY + ["seed"]).any()
    assert raw.groupby(KEY).size().eq(100).all() and raw.seed.between(81000, 81099).all()
    # Обидва підходи перевіряємо за реально доставленим у моделі тоннажем.
    # Запас є умовою відбору і не підвищує контрактну добову норму.
    tables = []
    for label, name in [("daily", "daily"), ("batch", "choices")]:
        data = pd.read_csv(OUT / (name + ".csv"))
        assert len(data) == 21840 and not data.duplicated(PAIR).any()
        assert data[KEY].notna().all().all()
        data["config"] = data[KEY[:3]].astype(int).astype(str).agg("_".join, axis=1)
        # Зведення по 100 прогонах до злиття запобігає дублюванню сирих даних.
        controls = pd.concat([raw.assign(miss=raw.minimum < plan).groupby(KEY).agg(
            cost=("cost", "mean"), hours=("hours", "mean"), failures=("miss", "sum")
        ).reset_index().assign(plan=plan) for plan in (3000, 4000)])
        checked = data.merge(controls, on=KEY + ["plan"], validate="m:1")
        assert len(checked) == len(data)
        checked["risk"] = checked.failures > 0
        tables.append(checked.set_index(PAIR)[["config", "cost", "hours", "failures",
                                               "risk"]].add_suffix("_" + label))
    pairs = tables[0].join(tables[1], validate="1:1").reset_index()
    assert not pairs.isna().any().any()
    pairs["saving"] = pairs.cost_daily - pairs.cost_batch
    pairs["same"] = pairs.config_daily == pairs.config_batch
    pairs["cheaper"] = pairs.saving > 0
    pairs["dearer"] = pairs.saving < 0
    assert pairs.loc[pairs.same, "saving"].eq(0).all()
    pairs.to_csv(OUT / "paired.csv", index=False)
    # За фіксованого критерію витрат зіставляємо прогноз і прямий відбір
    # на одних навчальних даних. Це окреме питання від зміни горизонту.
    ids = [c for c in PAIR if c != "method"]
    costs = pairs.pivot(index=ids, columns="method", values="cost_batch")
    risks = pairs.pivot(index=ids, columns="method", values="risk_batch")
    costs["saving"] = costs.direct - costs.RF
    costs["risk_RF"] = risks.RF
    costs["risk_direct"] = risks.direct
    costs.reset_index().groupby(["budget", "margin", "plan"]).agg(
        n=("RF", "size"), direct=("direct", "mean"), RF=("RF", "mean"),
        saving=("saving", "mean"), risk_direct=("risk_direct", "sum"),
        risk_RF=("risk_RF", "sum")).to_csv(OUT / "within_batch.csv", float_format="%.6f")
    # Окремо порівнюємо вихідні правила дисертації. Добовий відбір має
    # запас 5 %, а для партії діють класифікатор та норма без запасу.
    ids = [c for c in PAIR if c != "margin"]
    original = pairs[pairs.margin == 5][ids + ["cost_daily", "risk_daily", "failures_daily"]].merge(
        pairs[pairs.margin == 0][ids + ["cost_batch", "risk_batch", "failures_batch"]],
        on=ids, validate="1:1")
    original["saving"] = original.cost_daily - original.cost_batch
    original.groupby(["budget", "plan", "method"]).agg(
        n=("saving", "size"), daily=("cost_daily", "mean"), batch=("cost_batch", "mean"),
        saving=("saving", "mean"), risk_daily=("risk_daily", "sum"), risk_batch=("risk_batch", "sum"),
        failures_daily=("failures_daily", "sum"), failures_batch=("failures_batch", "sum")
    ).to_csv(OUT / "original_rules.csv", float_format="%.6f")
    # Кожне поєднання умов має ту саму вагу. За 100 % даних є один повний
    # набір сценаріїв, а за інших часток аналізуємо 30 поділів окремо.
    for name, fields in [("summary", GROUP), ("by_split", GROUP + ["split"]),
                         ("overall", ["budget", "margin", "method"])]:
        report = pairs.groupby(fields).agg(
            n=("same", "size"), same=("same", "sum"), cheaper=("cheaper", "sum"),
            dearer=("dearer", "sum"), daily=("cost_daily", "mean"),
            batch=("cost_batch", "mean"), saving=("saving", "mean"),
            hours_daily=("hours_daily", "mean"), hours_batch=("hours_batch", "mean"),
            risk_daily=("risk_daily", "sum"), risk_batch=("risk_batch", "sum"),
            failures_daily=("failures_daily", "sum"), failures_batch=("failures_batch", "sum"))
        report["saving_pct"] = 100 * report.saving / report.daily
        report.to_csv(OUT / (name + ".csv"), float_format="%.6f")


if __name__ == "__main__":
    main()
