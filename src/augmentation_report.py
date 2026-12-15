"""Оцінювання на незалежних логнормальних серіях."""
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from augmentation_fit import DEST, KEY, CTX, OUT, familiar


def main():
    preds = pd.read_csv(DEST/"predictions.csv")
    test = pd.read_csv(DEST/"grid_control.csv")
    assert len(test)==18360 and not test.duplicated(KEY+["seed"]).any()
    assert set(test.seed)==set(range(82000,82010))
    # Контрольні середні по десяти прогонах використовуємо лише після
    # вибору. Це орієнтир для близькості до мінімуму, не істинний оптимум.
    g = test.groupby(KEY,as_index=False).agg(worst=("minimum_full_day_tons","min"),
                                            mean_cost=("cost_uah","mean"))
    g["known"] = familiar(g)
    ok = g[g.worst>=4000]
    best = ok.groupby(CTX).mean_cost.min()
    near = ok[ok.known].groupby(CTX).mean_cost.min()
    print("Familiar feasible",len(ok[ok.known]),"best within",np.isclose(best,near).sum(),"max gap", (near-best).max())
    g.to_csv(DEST/"benchmark.csv",index=False)
    records=[]
    for method,frame in preds.groupby("method"):
        df = test.merge(frame,on=KEY,validate="m:1")
        assert len(df)==18360
        for scope,part in [("all",df),("familiar",df[familiar(df)]),("new",df[~familiar(df)])]:
            record = dict(method=method,scope=scope,n=len(part))
            for forecast,actual in [("hours","loading_hours"),("tons","minimum_full_day_tons"),("cost","cost_uah")]:
                record[forecast+"_mae"]=(part[actual]-part[forecast]).abs().mean()
            truth=part.minimum_full_day_tons>=4000
            record["accuracy"]=accuracy_score(truth,part.eligible)
            record["balanced"]=balanced_accuracy_score(truth,part.eligible)
            records.append(record)
    scores=pd.DataFrame(records)
    scores.to_csv(DEST/"metrics.csv",index=False)
    print(scores.round(4).to_string(index=False))
    controls = pd.read_csv(OUT/"control.csv").query("law=='lognormal'")
    extra=DEST/"extra_control.csv"
    if extra.exists():
        controls=pd.concat([controls,pd.read_csv(extra)],ignore_index=True)
    assert not controls.duplicated(KEY+["seed"]).any()
    # За однакового прогнозу спершу віддаємо перевагу знайомим
    # конфігураціям, а решту правил лишаємо без змін. Діагностичний
    # варіант потрібний, бо дві ознаки сталі в усій умовній історії.
    choices=pd.read_csv(DEST/"choices.csv")
    more=[]
    for method,f in preds.groupby("method"):
        ok=f[f.eligible & (f.tons>=4000)].copy()
        ok["novel"]=~familiar(ok)
        ok["ties"]=(ok.cost-ok.groupby(CTX).cost.transform("min")).abs()<1e-6
        pool=ok[ok.ties].sort_values(["novel",*KEY])
        best=pool.drop_duplicates(CTX).copy()
        best["tied_count"]=pool.groupby(CTX).size().reindex(pd.MultiIndex.from_frame(best[CTX])).values
        more.append(best.assign(scope="prefer_known"))
    choices=pd.concat([choices,*more],ignore_index=True)
    detail=choices.merge(controls,on=KEY,how="left")
    assert len(detail)==7200 and not detail.cost_uah.isna().any()
    assert set(detail.seed)==set(range(81000,81100))
    assert not detail.duplicated(["scope","method",*CTX,"seed"]).any()
    detail["fail"]=detail.minimum_full_day_tons<4000
    by=detail.groupby(["scope","method",*KEY],as_index=False).agg(
        mean_cost=("cost_uah","mean"),failures=("fail","sum"),ties=("tied_count","first"))
    by.to_csv(DEST/"decisions.csv",index=False)
    summary=detail.groupby(["scope","method"]).agg(mean_cost=("cost_uah","mean"),
        hours=("loading_hours","mean"),failures=("fail","sum"),n=("fail","size"))
    summary.to_csv(DEST/"summary.csv")
    print(summary.round(3))
    for scope,frame in by.groupby("scope"):
        print(scope,"shared",len(frame)-len(frame.drop_duplicates(KEY)))
    print(by[by.method=="history"].ties.describe())


if __name__=="__main__":
    main()
