"""Контроль прогнозів і рішень. Пороги та гіперпараметри тут не підбираємо."""
import numpy as np
import pandas as pd
from paper_train import KEY, CTX, IDX, DEST, ROOT, physical, save, familiar
from check_batch import controls
from inference import sign, holm

SOURCE = ROOT/"data/source"


def errors(pred,test):
    # Зіставляємо один прогноз з кожним окремим контрольним прогоном.
    data = test.merge(pred,on=KEY,validate="m:1")
    assert len(data)==len(test)
    truth = data.minimum_full_day_tons>=4000
    hit = data.eligible_pred==truth
    row = dict(n=len(data),accuracy=hit.mean(),missed_failures=(~truth & hit.eq(False)).sum(),
               actual_failures=(~truth).sum(),balanced_accuracy=(hit[truth].mean()+hit[~truth].mean())/2)
    for code,target in [("tons","minimum_full_day_tons"),("hours","loading_hours"),("cost","cost_uah")]:
        actual = data[target].values
        err = data[code].values-actual
        row[code+"_mae"] = np.abs(err).mean()
        row[code+"_r2"] = 1-(err@err)/((actual-actual.mean())**2).sum()
    return row


def read(name, dest=DEST):
    return pd.read_csv(dest/(name+".csv")).rename(columns={"eligible":"eligible_pred"})


def pick(f,prefer=False,known=familiar):
    # Пропускаємо лише прогнозований клас виконання норми з мінімальним
    # добовим тоннажем не менше 4000 т. Усі ціни стосуються цілої партії.
    ok = f[f.eligible_pred & (f.tons>=4000)].copy()
    pool = ok[(ok.cost-ok.groupby(CTX).cost.transform("min")).abs()<1e-6].copy()
    pool["ties"] = pool.groupby(CTX).cost.transform("size")
    pool["priority"] = (~known(pool)) & prefer
    best = pool.sort_values(["priority",*KEY]).drop_duplicates(CTX).sort_values(CTX)
    assert len(best)==12
    return best.drop(columns="priority")


def assess(block,ctrl):
    # Єдина матриця для кожного вибору. Колонки відповідають тим самим
    # 100 зернам, рядки відповідають 12 умовам у фіксованому порядку.
    a = ctrl.reindex(pd.MultiIndex.from_frame(block[KEY]))
    assert a.shape==(12,200) and not a.isna().any().any()
    c = a.cost_uah.values
    fail = a.minimum_full_day_tons.values<4000
    return block.assign(actual_cost=c.mean(1),failures=fail.sum(1)), c, fail


def pivot(ctrl, first=81000):
    assert not ctrl.duplicated(IDX).any() and set(ctrl.seed)==set(range(first,first+100))
    return ctrl.pivot(index=KEY,columns="seed",values=["cost_uah","minimum_full_day_tons"])


def batch(repeat=False):
    # Для повторної серії змінюємо лише поділи, контрольні зерна й потік бутстрепу.
    # Первинні файли залишаються окремими, прямий відбір здійснюємо заново.
    dest=DEST/"repeat" if repeat else DEST
    train,test = physical()
    # Прямий відбір за всіма десятьма прогонами. Контрольні дані не
    # використовуємо для ранжування альтернатив або перевірки допуску.
    ref = train.groupby(KEY,as_index=False).agg(cost=("cost_uah","mean"),
        tons=("minimum_full_day_tons","mean"),worst=("minimum_full_day_tons","min"))
    ref = pick(ref.assign(eligible_pred=ref.worst>=4000))
    ctrl = pivot(controls(repeat).rename(columns={"cost":"cost_uah","minimum":"minimum_full_day_tons"}),
                 first=181000 if repeat else 81000)
    base,c0,f0 = assess(ref,ctrl)
    details=[base.assign(method="direct",budget=100,split=0)]
    stats,metrics,changes=[],[],{}
    forecasts = read("batch_predictions",dest)
    masks={}
    for (budget,split),f in forecasts.groupby(["budget","split"]):
        known = set(f.index[f.known]%1836)
        assert len(known)==1836*budget//100
        if budget<100:
            assert masks.get(split,set())<known
            masks[split]=known
        for scope,frame in [("all",test),("unseen",test.merge(f.loc[~f.known,KEY],on=KEY))]:
            if len(frame):
                metrics.append(dict(budget=budget,split=split,scope=scope,**errors(f,frame)))
        choice,c,fail = assess(pick(f),ctrl)
        same = (choice[KEY].to_numpy()==base[KEY].to_numpy()).all(axis=1)
        details.append(choice.assign(same=same))
        delta = c-c0
        changes.setdefault(budget,[]).append(delta.mean(0))
        stats.append(dict(budget=budget,split=split,cost=c.mean(),delta=delta.mean(),
            same=same.sum(),risk=fail.any(1).sum(),failures=fail.sum()))
    save(pd.concat(details),"batch_choices",dest)
    m = pd.DataFrame(metrics)
    save(m,"accuracy_splits",dest)
    save(m.drop(columns="split").groupby(["scope","budget"],as_index=False).mean(),"accuracy",dest)
    s = pd.DataFrame(stats)
    assert len(s)==(90 if repeat else 91)
    save(s,"batch_splits",dest)
    # Для скорочених вибірок коригуємо три порівняння. Повна сітка не
    # залежить від поділу, тому подаємо її окремо як описовий результат.
    rng=np.random.default_rng(20261216 if repeat else 20261215)
    w,v=[rng.multinomial(n,np.full(n,1/n),size=50000)/n for n in (30,100)]
    rows,boot=[],[]
    for b,g in s.groupby("budget"):
        row=dict(budget=b,splits=len(g),direct_cost=c0.mean(),rf_cost=g.cost.mean(),
            delta=g.delta.mean(),direct_risk=f0.any(1).sum(),direct_fails=f0.sum(),
            same=g.same.sum(),recommendations=12*len(g),risk=g.risk.sum(),
            failed_runs=g.failures.sum(),evaluations=1200*len(g),
            fail_pct=100*g.failures.mean()/1200)
        if b<100:
            # Кожна репліка зберігає парність. Повторне використання тієї
            # самої рекомендації не збільшує число незалежних симуляцій.
            x=np.array(changes[b])
            assert x.shape==(30,100)
            boot.append(np.einsum("bi,ir,br->b",w,x,v,optimize=True))
            worse,better,p=sign(g.risk.to_numpy()-f0.any(1).sum())
            row.update(worse=worse,better=better,p_sign=p)
        rows.append(row)
    out=pd.DataFrame(rows)
    z=np.asarray(boot)
    se=z.std(1,ddof=1)
    center=out.delta.values[:3]
    mx=np.max(abs((z-center[:,None])/se[:,None]),axis=0)
    critical=np.quantile(mx,.95)
    out.loc[:2,"lo95"]=center-critical*se
    out.loc[:2,"hi95"]=center+critical*se
    out.loc[:2,"p_max"]=[(1+(mx>=abs(t)).sum())/50001 for t in center/se]
    out.loc[:2,"p_holm"]=holm(out.p_sign.values[:3])
    save(out,"batch_summary",dest)
    print(out.round(5).to_string(index=False))


def augment():
    test=pd.read_csv(SOURCE/"grid_control.csv")
    assert len(test)==18360 and set(test.seed)==set(range(82000,82010))
    assert not test.duplicated(IDX).any()
    ctrl=pivot(pd.read_csv(SOURCE/"history_control.csv"))
    metrics,decisions=[],[]
    for name,f in read("history_predictions").groupby("method"):
        for scope,t in [("all",test),("familiar",test[familiar(test)]),("new",test[~familiar(test)])]:
            metrics.append(dict(method=name,scope=scope,**errors(f,t)))
        # Знайомі варіанти і повну сітку перевіряємо окремо. Третя
        # перевірка ізолює наслідки однакових оцінок для різної техніки.
        for scope in ("familiar","all","prefer_known"):
            choice=pick(f[familiar(f)] if scope=="familiar" else f,scope=="prefer_known")
            detail,_,_=assess(choice,ctrl)
            decisions.append(detail.assign(scope=scope))
    save(pd.DataFrame(metrics),"history_metrics")
    detail=pd.concat(decisions)
    save(detail,"history_choices")
    summary=detail.groupby(["scope","method"],as_index=False).agg(
        mean_cost=("actual_cost","mean"),fails=("failures","sum"),risk=("failures",lambda x:(x>0).sum()),
        ties=("ties",lambda x:(x>1).sum()))
    save(summary,"history_summary")
    print(summary.round(2).to_string(index=False))


if __name__=="__main__":
    batch()
    augment()
