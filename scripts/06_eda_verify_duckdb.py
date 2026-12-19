"""EDA 수치 독립 재계산 — pandas 파이프라인(common.py 키워드 매핑, 04_preprocess.py)을 쓰지 않는다.

DuckDB SQL로 원자료 CSV를 직접 읽는다. 컬럼은 이름이 아니라 위치로 고른다(2009~2017 모두 같은 위치,
06 작성 시 헤더를 출력해 확인). 연령코드 통일도 여기서 따로 구현한다.
비교 대상: processed parquet에서 같은 수치를 계산한 값. 차이가 허용오차를 넘으면 FAIL.
출력: reports/eda/V2_duckdb_vs_pandas.csv
"""
import duckdb
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "eda"
POS = {"sex": 2, "age": 3, "height": 5, "weight": 6, "waist": 7, "sbp": 12, "dbp": 13, "smk": 25}

con = duckdb.connect()
rows = []
for y in range(2009, 2018):
    enc = "utf-8" if y == 2009 else "cp949"
    src = f"read_csv('{(RAW / f'건강검진정보_{y}.csv').as_posix()}', encoding='{enc}', header=true, all_varchar=true)"
    cols = con.sql(f"select * from {src} limit 0").columns
    c = {k: f'"{cols[i]}"' for k, i in POS.items()}
    num = lambda k: f"try_cast({c[k]} as double)"
    age = f"try_cast({c['age']} as int) + {4 if y <= 2013 else 0}"  # 2013 이전 1=20~24세
    q = f"""
    with t as (select {num('sex')} sex, {age} age, {num('height')} h, {num('weight')} w,
                      case when {num('waist')} between 40 and 200 then {num('waist')} end waist,
                      {num('sbp')} sbp, {num('dbp')} dbp, {num('smk')} smk from {src})
    select count(*) n,
           avg(case when sex=1 then 1.0 else 0 end) male_share,
           avg(case when age between 5 and 8 then 1.0 else 0 end) age2039_share,
           avg(h) mean_height, avg(w) mean_weight,
           avg(case when sex=1 then waist end) male_waist,
           avg(case when sex=2 then (waist>=85)::int end) female_abd_obesity,
           avg(case when sbp % 10 = 0 then 1.0 else 0 end) sbp_digit0,
           avg(case when sex=2 and smk is not null then (smk=3)::int end) female_cur_smoke,
           avg(case when sex=1 and smk is not null then (smk=3)::int end) male_cur_smoke
    from t"""
    r = con.sql(q).df().iloc[0].to_dict()
    r["year"] = y
    rows.append(r)
duck = pd.DataFrame(rows).set_index("year")

df = pd.read_parquet(ROOT / "data" / "processed" / "health_2009_2017.parquet",
                     columns=["year", "sex", "age_code", "height", "weight", "waist", "sbp", "smk"])
g = df.groupby("year")
pdv = pd.DataFrame({
    "n": g.size(),
    "male_share": g.sex.apply(lambda s: (s == 1).mean()),
    "age2039_share": g.age_code.apply(lambda s: s.between(5, 8).mean()),
    "mean_height": g.height.mean(), "mean_weight": g.weight.mean(),
    "male_waist": df[df.sex == 1].groupby("year").waist.mean(),
    "female_abd_obesity": df[df.sex == 2].groupby("year").waist.apply(lambda s: (s.dropna() >= 85).mean()),
    "sbp_digit0": g.sbp.apply(lambda s: (s % 10 == 0).mean()),
    "female_cur_smoke": df[df.sex == 2].groupby("year").smk.apply(lambda s: (s.dropna() == 3).mean()),
    "male_cur_smoke": df[df.sex == 1].groupby("year").smk.apply(lambda s: (s.dropna() == 3).mean()),
})

TOL = 1e-3  # 비율·평균 허용오차 (전처리의 이상값 결측 처리 0.1% 미만 차이를 감안)
res = []
for col in duck.columns:
    for y in duck.index:
        a, b = float(duck.loc[y, col]), float(pdv.loc[y, col])
        res.append({"year": y, "지표": col, "duckdb_원자료": a, "pandas_전처리": b,
                    "차이": a - b, "판정": "PASS" if abs(a - b) <= TOL * max(1, abs(b)) else "FAIL"})
res = pd.DataFrame(res)
res.to_csv(OUT / "V2_duckdb_vs_pandas.csv", index=False, encoding="utf-8-sig")
print(res.groupby("지표").agg(최대차이=("차이", lambda s: s.abs().max()), FAIL=("판정", lambda s: (s == "FAIL").sum())))
print("FAIL 상세:\n", res[res.판정 == "FAIL"].to_string() if (res.판정 == "FAIL").any() else "없음")
