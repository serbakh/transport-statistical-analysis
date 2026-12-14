"""Порівняння витрат за однакових планів, умов та контрольних зерен."""
import pandas as pd
from margin_cost import PRIOR, BASE, OUT, PAIR, KEY, REPS


def main():
    choices = pd.read_csv(OUT / "choices.csv")
    raw = pd.concat([pd.read_csv(BASE / "runs.csv"), pd.read_csv(PRIOR / "additional_runs.csv"), pd.read_csv(OUT / "additional_runs.csv")])
    assert not raw.duplicated(KEY + ["seed"]).any()
    assert raw.groupby(KEY).size().eq(REPS).all()
    # Спільна конфігурація має один набір контрольних результатів незалежно
    # від частоти її вибору. Кожен поділ і кожна пара умов мають однакову вагу.
    # У поточній серії перевіряємо повноту відбору перед порівнянням витрат.
    assert choices.score.notna().all() and len(choices) == 11520
    data = choices.merge(raw, on=KEY)
    assert len(data) == len(choices) * REPS
    data["fail"] = data.minimum < data.plan
    data["first_fail"] = data["first"] < data.plan
    data["config"] = data[KEY[:3]].astype(str).agg("_".join, axis=1)
    agg = data.groupby(PAIR + ["method"]).agg(
        config=("config", "first"), unseen=("unseen", "first"), cost=("cost", "mean"),
        hours=("hours", "mean"), failures=("fail", "sum"), first_fail=("first_fail", "sum"))
    pairs = agg.unstack("method")
    pairs.columns = ["_".join(c) for c in pairs.columns]
    pairs = pairs.reset_index()
    # Додатна різниця відповідає меншим витратам за рекомендацією RF.
    pairs["saving"] = pairs.cost_direct - pairs.cost_RF
    pairs["same"] = pairs.config_direct == pairs.config_RF
    assert (pairs.loc[pairs.same, "saving"] == 0).all()
    pairs["cheaper"] = pairs.saving > 0
    pairs["dearer"] = pairs.saving < 0
    # Розрізняємо кількість порушень у прогонах та кількість рішень,
    # для яких хоча б раз зафіксовано недотримання добового плану.
    for method in ("direct", "RF"):
        pairs["risk_" + method] = pairs["failures_" + method] > 0
    # Зміна вартості за того самого плану, поділу та умов відносно 5 %.
    ids = PAIR[1:]
    for method in ("RF", "direct"):
        ref = pairs[pairs.margin == 5].set_index(ids)["cost_" + method]
        pairs["delta_" + method] = pairs["cost_" + method] - ref.reindex(
            pd.MultiIndex.from_frame(pairs[ids])).to_numpy()
        pairs["always_" + method] = pairs["failures_" + method] == REPS
    pairs.to_csv(OUT / "pairs.csv", index=False)
    for fields, name in [([], "overall"), (["split", "plan"], "by_split"), (["plan"], "summary"),
                         (["plan", *KEY[3:]], "conditions")]:
        report = pairs.groupby(["budget", "margin", *fields]).agg(
            cases=("same", "size"), same=("same", "sum"), unseen=("unseen_RF", "sum"),
            cheaper=("cheaper", "sum"), dearer=("dearer", "sum"),
            direct=("cost_direct", "mean"), RF=("cost_RF", "mean"), saving=("saving", "mean"),
            hours_direct=("hours_direct", "mean"), hours_RF=("hours_RF", "mean"),
            failures_direct=("failures_direct", "sum"), failures_RF=("failures_RF", "sum"),
            risk_direct=("risk_direct", "sum"), risk_RF=("risk_RF", "sum"),
            always_RF=("always_RF", "sum"), always_direct=("always_direct", "sum"),
            delta_RF=("delta_RF", "mean"), delta_direct=("delta_direct", "mean"),
            first_direct=("first_fail_direct", "sum"), first_RF=("first_fail_RF", "sum"))
        report["saving_pct"] = 100 * report.saving / report.direct
        report.to_csv(OUT / (name + ".csv"), float_format="%.6f")
    # Повторний розрахунок попередньої серії має збігатися до округлення.
    prev = pd.read_csv(PRIOR / "summary.csv").query("budget < 75")
    check = pd.read_csv(OUT / "summary.csv").query("margin == 5")
    pd.testing.assert_frame_equal(prev.reset_index(drop=True), check[prev.columns].reset_index(drop=True))
    print(pd.read_csv(OUT / "overall.csv").to_string(index=False))


if __name__ == "__main__":
    main()
