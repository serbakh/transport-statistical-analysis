"""Порівняння RF на скороченій сітці з прямим відбором на повній сітці."""
import numpy as np
import pandas as pd
from check_batch import controls, OUT, KEY
from inference import sign, holm

DEST = OUT.parent / "full_reference"
B = 50000
GROUP = ["budget", "plan", "margin"]
CTX = KEY[3:]
MATCH = ["plan", "margin", *CTX]


def main():
    # Порівнюємо лише рішення щодо повної партії. Норму й запас
    # не змінюємо між двома способами. Прямий відбір фіксований.
    choices = pd.read_csv(OUT / "choices.csv")
    base = choices.query("method=='direct' and budget==100")
    rf = choices.query("method=='RF' and budget<100")
    assert len(base)==120 and len(rf)==10800
    pairs = rf.merge(base[MATCH+KEY[:3]],on=MATCH,validate="m:1",suffixes=("","_base"))
    assert len(pairs)==len(rf)
    raw = controls().pivot(index=KEY, columns="seed",values=["cost","minimum"])
    # Відновлюємо результати для кожної рекомендації. За повторного
    # вибору конфігурації використовуємо ті самі контрольні прогони.
    for suffix in ("","_base"):
        cols = [k+suffix for k in KEY[:3]]+CTX
        idx = pd.MultiIndex.from_frame(pairs[cols], names=KEY)
        c = raw.reindex(idx)
        assert not c.isna().any().any()
        pairs["cost"+suffix] = c.cost.mean(axis=1).values
        pairs["fails"+suffix] = (c.minimum.values < pairs.plan.values[:,None]).sum(axis=1)
    pairs["delta"] = pairs.cost-pairs.cost_base
    pairs["same"] = (pairs[KEY[:3]].values==pairs[[k+"_base" for k in KEY[:3]]].values).all(1)
    assert pairs.loc[pairs.same,"delta"].eq(0).all()
    # Повторна вибірка поділів та контрольних зерен проводиться незалежно.
    # Ваги спільні для всіх порівнянь, усі 12 умов мають однакову вагу.
    rng = np.random.default_rng(20261215)
    w,v = [rng.multinomial(n,np.full(n,1/n),size=B)/n for n in (30,100)]
    rows, boot = [], []
    for group, block in pairs.groupby(GROUP):
        budget, plan, margin = group
        block = block.sort_values(["split",*CTX])
        assert block.split.unique().tolist()==list(range(42,72))
        assert not block.duplicated(["split",*CTX]).any() and len(block)==360
        def matrix(suffix):
            cols = [k+suffix for k in KEY[:3]]+CTX
            idx = pd.MultiIndex.from_frame(block[cols],names=KEY)
            return raw.cost.reindex(idx).values.reshape(30,12,100).mean(axis=1)
        # Додатне значення означає дорожчу рекомендацію RF.
        diff = matrix("") - matrix("_base")
        assert np.isclose(diff.mean(),block.delta.mean())
        boot.append(np.einsum("bi,ir,br->b",w,diff,v,optimize=True))
        # Ризик рахуємо окремо для рішень і прогонів. Для знакового
        # критерію одиницею порівняння є поділ за фіксованого контролю.
        failures = block.fails.values.reshape(30,12)
        baseline = block.fails_base.values.reshape(30,12)
        assert (baseline==baseline[0]).all()
        count = (failures>0).sum(axis=1)
        count0 = (baseline[0]>0).sum()
        worse,better,p = sign(count-count0)
        rows.append(dict(budget=budget,plan=plan,margin=margin,base_uah=block.cost_base.mean(),
            rf_uah=block.cost.mean(),delta_uah=diff.mean(),same_of_360=block.same.sum(),
            cheaper_of_360=(block.delta<0).sum(),dearer_of_360=(block.delta>0).sum(),
            base_risk_of_12=count0,rf_risk_of_360=count.sum(),
            base_fail_of_1200=baseline[0].sum(),rf_fail_of_36000=failures.sum(),
            worse_splits=worse,better_splits=better,p_sign=p))
    s = pd.DataFrame(rows)
    assert len(s)==30
    # Контролюємо множинність окремо для 30 порівнянь надійності
    # та 30 порівнянь середніх витрат. Збіги не є доказом еквівалентності.
    s["p_holm"] = holm(s.p_sign)
    z = np.asarray(boot)
    se = z.std(axis=1,ddof=1)
    center = s.delta_uah.to_numpy()
    assert (se>0).all()
    maximum = np.abs((z-center[:,None])/se[:,None]).max(axis=0)
    crit = np.quantile(maximum,.95)
    s["lower95"] = center-crit*se
    s["upper95"] = center+crit*se
    s["p_max"] = [(1+(maximum>=abs(t)).sum())/(B+1) for t in center/se]
    # Зіставляємо кожну середню вартість з вихідними таблицями.
    ref = pd.read_csv(OUT/"within_batch.csv").set_index(GROUP)
    for r in s.itertuples():
        assert abs(ref.loc[(100,r.plan,r.margin),"direct"]-r.base_uah)<1e-4
        assert abs(ref.loc[(r.budget,r.plan,r.margin),"RF"]-r.rf_uah)<1e-4
    DEST.mkdir(exist_ok=True)
    # Після оцінювання перевіряємо, чи пройшов би вибраний RF склад
    # обидві умови допуску прямого відбору за повними даними.
    # Ця діагностика не впливає на навчання або початкове рішення.
    physical = pd.read_csv(OUT.parents[1]/"data/source/physical_runs.csv")
    full = physical.query("phase=='training'").rename(columns={
        "trucks": KEY[0], "loaders": KEY[1]})
    stats = full.groupby(KEY).minimum_full_day_tons.agg(
        full_mean="mean",full_min="min",runs="size").reset_index()
    assert len(stats)==1836 and stats.runs.eq(10).all()
    pairs = pairs.merge(stats,on=KEY,validate="m:1")
    pairs["threshold"] = pairs.plan*(100+pairs.margin)/100
    pairs["passes_full"] = (pairs.full_min>=pairs.plan)&(pairs.full_mean>=pairs.threshold)
    assert len(pairs)==10800 and pairs.tons.ge(pairs.threshold).all()
    s.to_csv(DEST/"summary.csv",index=False,float_format="%.10g")
    pairs.to_csv(DEST/"pairs.csv",index=False)
    print(crit)
    print(s[["budget","plan","margin","delta_uah","lower95","upper95","base_risk_of_12","rf_risk_of_360","p_holm"]].round(3).to_string(index=False,header=False))


if __name__=="__main__":
    main()
