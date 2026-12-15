"""Звіряння з початковими даними та підготовка таблиць для статті."""
import pandas as pd
import numpy as np
from paper_train import ROOT, KEY, CTX, DEST, save
from paper_score import read, AUG


def main():
    # Порівнюємо результат кожного поділу зі збереженим раніше відбором.
    choices=read("batch_choices")
    cols=["method","budget","split",*CTX]
    old=pd.read_csv(ROOT/"results/full_batch/choices.csv")
    old=old.query("plan==4000 and margin==0 and (method=='RF' or budget==100)")
    assert len(old)==len(choices)==1104
    for data in [old,choices]:
        assert not data.duplicated(cols).any()
    assert old.sort_values(cols)[KEY].reset_index(drop=True).equals(
        choices.sort_values(cols)[KEY].reset_index(drop=True))
    daily=read("daily_summary")
    assert daily.misses.tolist()==pd.read_csv(ROOT/"results/reserve/summary.csv").misses.tolist()
    ref=pd.read_csv(ROOT/"results/full_reference/summary.csv").query("plan==4000 and margin==0")
    b=read("batch_summary")
    assert np.allclose(ref.delta_uah,b.delta[:3],atol=1e-5,rtol=0)
    assert np.array_equal(ref.rf_fail_of_36000,b.failed_runs[:3])
    # Подаємо первинну поправку на всі 30 порівнянь поруч із повторним
    # аналізом трьох вибірок. У такий спосіб видно вплив звуження гіпотез.
    save(b.merge(ref[["budget","lower95","upper95","p_max","p_holm"]],on="budget",
                 how="left",suffixes=("_3","_30")),"multiplicity")
    by=choices.groupby(["method","budget",*CTX],as_index=False).agg(
        failures=("failures","sum"),n=("failures","size"),mean_cost=("actual_cost","mean"))
    save(by.assign(evaluations=100*by.n,fail_pct=by.failures/by.n),"conditions")
    a=read("accuracy").query("scope=='all'")
    save(a[["budget","tons_mae","hours_mae","cost_mae","accuracy"]].merge(
        b[["budget","rf_cost","delta","same","recommendations","risk","fail_pct"]],on="budget"),
        "batch_overview")
    # Після доповнення порівнюємо саме конфігурації, а не тільки середню ціну.
    d=read("history_choices")
    assert len(d)==144
    for scope,grp in d.groupby("scope"):
        tested=grp[grp.method!="history"] if scope=="all" else grp
        assert len(tested[KEY].drop_duplicates())==12
    # Для графічного порівняння законів використовуємо лише нові
    # конфігурації. Формуємо первинні координати для рисунків 5 і 6.
    test=pd.read_csv(AUG/"grid_control.csv")
    pred=read("history_predictions")
    from paper_train import familiar
    assert len(read("history")[KEY[:3]].drop_duplicates())==16
    assert len(test[familiar(test)])==1920
    new=test[~familiar(test)]
    means=new.groupby(KEY,as_index=False).minimum_full_day_tons.mean()
    points=means.merge(pred[KEY+["method","tons"]],on=KEY,validate="1:m")
    assert len(points)==1644*4
    save(points,"scatter")
    joined=new.merge(pred[KEY+["method","cost"]],on=KEY)
    joined["ae"]=(joined.cost_uah-joined.cost).abs()
    region=joined.groupby(["method",*CTX],as_index=False).ae.mean()
    save(region,"history_by_condition")
    print("OK",len(choices),len(d),len(points))


if __name__=="__main__":
    main()
