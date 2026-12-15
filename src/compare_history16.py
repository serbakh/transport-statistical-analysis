"""Порівняння двох варіантів умовної історії без перезапису даних статті."""
import pandas as pd
from paper_train import GRID, physical, learn, PARAMS, IDX, KEY, familiar, ROOT
from paper_score import read, errors, LAW, AUG, pivot, assess, pick, CTX

out=ROOT/'results'/'history16'
out.mkdir(exist_ok=True)
PARAMS['n_jobs']=4

wide=familiar

# Відтворюємо старий варіант окремо, оскільки основні таблиці статті
# тепер описують 16 складів. Не використовуємо старі кешовані прогнози.
from augmentation_fit import familiar as narrow
base,_=physical()
laws=pd.read_csv(LAW/'training.csv')
def align(law):
    return laws[laws.law==law].set_index(IDX).loc[pd.MultiIndex.from_frame(base[IDX])].reset_index()
log=align('lognormal')
known=log[narrow(log)]
assert len(known)==480
forecasts=[learn(known,GRID,'history')]
for label,extra in [('uniform',base),('triangular',align('triangular')),('lognormal',log)]:
    data=pd.concat([known,extra[~narrow(extra)]]).sort_index()
    assert data[IDX].equals(base[IDX])
    forecasts.append(learn(data,GRID,label))
original=pd.concat(forecasts).rename(columns={'eligible':'eligible_pred'})
new=read('history_predictions')
test=pd.read_csv(AUG/'grid_control.csv')
assert set(test.seed)==set(range(82000,82010)) and not test.duplicated(IDX).any()
metrics=[]
choices=[]
for k,df,mask in [(4,original,narrow),(16,new,wide)]:
    # Перевагу за однакових прогнозів надаємо знайомим саме цій моделі складам.

    for label,f in df.groupby('method'):
        for scope,m in [('common137',~wide(test)),('own_new',~mask(test)),('all',test.index>=0),('added12',wide(test)&~narrow(test)),('one_loader',test[KEY[1]]==1)]:
            metrics.append(dict(k=k,method=label,scope=scope,**errors(f,test[m])))
        for scope in ['familiar','all','prefer_known']:
            selected=pick(f[mask(f)] if scope=='familiar' else f,scope=='prefer_known',known=mask)
            choices.append(selected.assign(k=k,scope=scope))
pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
choices=pd.concat(choices)
choices.to_csv(out/'choices.csv',index=False)
ctrl=pd.concat([pd.read_csv(LAW/'control.csv').query("law=='lognormal'"),pd.read_csv(AUG/'extra_control.csv')])
if (out/'extra.csv').exists():
    ctrl=pd.concat([ctrl,pd.read_csv(out/'extra.csv')])
missing=choices[KEY].drop_duplicates().merge(ctrl[KEY].drop_duplicates(),how='left',indicator=True).query("_merge=='left_only'")[KEY]
if len(missing):
    print(missing.to_string(index=False))
    missing.to_csv(out/'missing.csv',index=False)
    raise SystemExit(1)
# Перевіряємо кожне рішення на тих самих ста незалежних прогонах.
control=pivot(ctrl)
rows=[]
for (k,label,scope),g in choices.groupby(['k','method','scope']):
    detail,_,_=assess(g,control)
    rows.append(detail)
detail=pd.concat(rows)
detail.to_csv(out/'details.csv',index=False)
summary=detail.groupby(['k','method','scope']).agg(cost=('actual_cost','mean'),fails=('failures','sum'),ties=('ties',lambda x:sum(x>1)))
summary.to_csv(out/'summary.csv')
print(summary.loc[16])
