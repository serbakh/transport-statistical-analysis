"""Незалежне звіряння підсумків за ключами сценаріїв і контрольними прогонами."""
from pathlib import Path
import numpy as np
import pandas as pd
from math import comb
from check_batch import ROOT, KEY
old=ROOT/'paper/data'
out=old/'repeat'
def read(folder,name):
    return pd.read_csv(folder/(name+'.csv'))

# У двох серіях зіставляємо ті самі дванадцять зовнішніх умов.
# Унікальні прогони не слід плутати з повторним використанням їхніх результатів.
baselines=[]
sets=[]
for folder,control in [(old,'batch_control'),(out,'repeat_control')]:
    ref=read(folder,'batch_choices').query("method=='direct'").sort_values(KEY[3:])
    assert len(ref)==12
    baselines.append(ref[KEY].to_numpy())
    ctrl=read(ROOT/'data/source',control)
    sets.append(set(ctrl.seed))
    assert not ctrl.duplicated(KEY+['seed']).any() and ctrl.groupby(KEY).size().eq(100).all()
    direct=ref[KEY].merge(ctrl,on=KEY)
    assert len(direct)==1200
    print(folder.name,'контроль',len(ctrl),'база',direct.cost.mean(),(direct.minimum<4000).sum())
    print(direct[direct.minimum<4000].groupby(KEY).size())
assert np.array_equal(*baselines) and sets[0].isdisjoint(sets[1])
pred=read(out,'batch_predictions')
assert len(pred)==90*1836
# Вкладені підвибірки формуємо одним поділом на кожне зерно.
# Перевіряємо, що жодної з 90 нових вибірок не було у першій серії.
initial=read(old,'batch_predictions')
seen={frozenset(map(tuple,g[KEY].to_numpy())) for _,g in
      initial[initial.known].groupby(['budget','split'])}
assert len(seen)==91
for split in range(1042,1072):
    last=set()
    for b in (25,50,75):
        f=pred[(pred.split==split)&(pred.budget==b)&pred.known]
        keys=frozenset(map(tuple,f[KEY].to_numpy()))
        assert last<keys and len(keys)==1836*b//100 and keys not in seen
        last=keys
        seen.add(keys)
sel=read(out,'batch_choices')
summary=read(out,'batch_summary')
errors=[]
p=[]
for row in summary.itertuples():
    rec=sel.query("method=='RF' and budget==@row.budget")
    assert len(rec)==360
    runs=rec[KEY+['split']].merge(ctrl,on=KEY)
    assert len(runs)==36000 and (runs.minimum<4000).sum()==row.failed_runs
    assert abs(runs.cost.mean()-direct.cost.mean()-row.delta)<1e-5
    # Одна рекомендація із порушенням рахується один раз навіть за 100 невдач.
    nbad=runs.assign(bad=runs.minimum<4000).groupby(['split']+KEY).bad.any().groupby(level=0).sum()
    nd=(direct.groupby(KEY).minimum.min()<4000).sum()
    x,y=(nbad>nd).sum(),(nbad<nd).sum()
    assert (x,y,nbad.sum())==(row.worse,row.better,row.risk)
    n=int(x+y)
    p.append(min(1.,2*sum(comb(n,j) for j in range(min(x,y)+1))/2**n))
    errors.append(runs[runs.minimum<4000].groupby(KEY).size().reset_index(name='fails').assign(budget=row.budget))
    print(row.budget,'ризик за поділами',nbad.value_counts().to_dict())
# Повторно обчислюємо послідовну поправку Голма без бібліотеки статистики.
m=0
for j,i in enumerate(np.argsort(p)):
    m=max(m,min(1,p[i]*(3-j)))
    assert abs(m-summary.p_holm.iloc[i])<1e-9
failure=pd.concat(errors)
failure.to_csv(out/'failures.csv',index=False,lineterminator='\n')
print(failure.to_string(index=False))
combined=pd.concat([read(old,'batch_summary').query("budget<100").assign(series='original'),summary.assign(series='repeat')])
# Формуємо порівняння у порядку рядків таблиці 5, до округлення.
combined.sort_values(['budget','series']).to_csv(out/'comparison.csv',index=False,lineterminator='\n')
assert len(ctrl)==7000 and len(sel)==1092
assert set(ctrl.seed)==set(range(181000,181100))
assert not sel.duplicated(['budget','split',*KEY[3:]]).any()
assert set(map(tuple,sel[KEY].values))==set(map(tuple,ctrl[KEY].values))
print('OK')
