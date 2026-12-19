"""확증 분석 핵심 수치 독립 재계산 (DuckDB, 원자료 CSV 직접, 컬럼 위치 기반 — pandas 파이프라인 미사용).

중간값 BMI(개인 판정) 정의로 H1 주지표·보조지표, H2 성별 20~39 vs 60+ 비율, 20~39세 단순 위험군 비율(2009, 2017)을 계산하고
같은 정의로 parquet에서 계산한 값과 비교한다. (확률 가중 주 결과는 중간값 결과와의 근접성으로 간접 확인)
"""
import duckdb, numpy as np, pandas as pd
from common import ROOT, PROCESSED

RAW = ROOT / "data" / "raw"
POS = {"sex": 2, "age": 3, "h": 5, "w": 6, "waist": 7, "sbp": 12, "dbp": 13, "fbg": 14, "tc": 15, "tg": 16, "hdl": 17, "smk": 25}
con = duckdb.connect()


def raw_sql(y):
    enc = "utf-8" if y == 2009 else "cp949"
    src = f"read_csv('{(RAW / f'건강검진정보_{y}.csv').as_posix()}', encoding='{enc}', header=true, all_varchar=true)"
    cols = con.sql(f"select * from {src} limit 0").columns
    n = {k: f'try_cast("{cols[i]}" as double)' for k, i in POS.items()}
    sh = -2.5 if y in (2014, 2015) else 2.5
    return f"""
    with r as (select {n['sex']} sex, {n['age']} + {4 if y <= 2013 else 0} age, {n['h']} h, {n['w']} w,
        case when {n['waist']} between 40 and 200 then {n['waist']} end waist,
        {n['sbp']} sbp0, {n['dbp']} dbp0, {n['fbg']} fbg, {n['tc']} tc, {n['tg']} tg, {n['hdl']} hdl0, {n['smk']} smk from {src}),
    c as (select *, case when sbp0 between 60 and 300 and dbp0 between 30 and 200 and dbp0 < sbp0 then sbp0 end sbp,
                    case when sbp0 between 60 and 300 and dbp0 between 30 and 200 and dbp0 < sbp0 then dbp0 end dbp,
                    case when hdl0 between 5 and 200 and (tc is null or hdl0 < tc) then hdl0 end hdl,
                    (w + {sh}) / power((h + {sh}) / 100, 2) bmi from r),
    m as (select *, (case when sex=1 then waist>=90 else waist>=85 end)::int + (sbp>=130 or dbp>=85)::int + (fbg>=100)::int
                    + (tg>=150)::int + (case when sex=1 then hdl<40 else hdl<50 end)::int as n,
                    (smk<>3 and sbp<=139 and dbp<=89 and bmi>=18.5 and bmi<25)::int disc
          from c where smk is not null and sbp is not null and h is not null)
    select * from m where n is not null"""


rows = []
q = raw_sql(2017)
d = con.sql(f"""select avg(case when n>=3 then disc end) h1, sum(disc*(n>=3)::int)/sum(disc) aux,
   sum(case when sex=2 and age between 5 and 8 then disc*(n>=3)::int end)/sum(case when sex=2 and age between 5 and 8 then disc end) f_young,
   sum(case when sex=2 and age>=13 then disc*(n>=3)::int end)/sum(case when sex=2 and age>=13 then disc end) f_old from ({q})""").df().iloc[0]
rows += [("2017 H1 주지표(중간값)", d.h1), ("2017 할인대상중위험군(중간값)", d.aux),
         ("2017 여 20~39 할인대상중위험군", d.f_young), ("2017 여 60+ 할인대상중위험군", d.f_old)]
for y in (2009, 2017):
    v = con.sql(f"select avg((n>=3)::int) from ({raw_sql(y)}) where age between 5 and 8").fetchall()[0][0]
    rows.append((f"{y} 20~39세 위험군(단순)", v))
duck = pd.Series(dict(rows))

p = pd.read_parquet(PROCESSED / "health_2009_2017.parquet",
                    columns=["year", "sex", "age_code", "sbp", "dbp", "smk", "height", "bmi_mid", "mets"])
p = p[p.mets.notna() & p.smk.notna() & p.sbp.notna() & p.dbp.notna() & p.height.notna()]
p["mets"] = p.mets.astype(float)
p["disc"] = ((p.smk != 3) & (p.sbp <= 139) & (p.dbp <= 89) & p.bmi_mid.between(18.5, 25, inclusive="left")).astype(float)
t = p[p.year == 2017]
fy, fo = t[(t.sex == 2) & t.age_code.between(5, 8)], t[(t.sex == 2) & (t.age_code >= 13)]
pdv = pd.Series({"2017 H1 주지표(중간값)": t[t.mets == 1].disc.mean(), "2017 할인대상중위험군(중간값)": t[t.disc == 1].mets.mean(),
                 "2017 여 20~39 할인대상중위험군": fy[fy.disc == 1].mets.mean(), "2017 여 60+ 할인대상중위험군": fo[fo.disc == 1].mets.mean(),
                 "2009 20~39세 위험군(단순)": p[(p.year == 2009) & p.age_code.between(5, 8)].mets.mean(),
                 "2017 20~39세 위험군(단순)": p[(p.year == 2017) & p.age_code.between(5, 8)].mets.mean()})
r = pd.DataFrame({"duckdb_원자료": duck, "pandas_전처리": pdv})
r["차이"] = r.iloc[:, 0] - r.iloc[:, 1]
r["판정"] = np.where(r.차이.abs() < 1e-3, "PASS", "FAIL")
r.to_csv(ROOT / "reports" / "confirmatory" / "V_duckdb_check.csv", encoding="utf-8-sig")
print(r.to_string())
