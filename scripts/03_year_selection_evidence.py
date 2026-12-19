"""분석 연도(2009~2017) 선택 근거가 되는 수치를 계산해 reports/year_selection/ 에 저장한다.

E1. 연도별 대사증후군 5요소 변수 제공 여부
E2. 연도별 중성지방(TG)·HDL 측정률 — 전체 / 20~39세 남성 / 20~39세 여성
E3. 2019년 성별 × 연령대별 TG 측정률 (제도 변경 패턴 확인)
E4. 2019년 20~39세 남성: TG 측정자 vs 미측정자의 다른 지표 비교 (선택 편향 확인)
"""
import pandas as pd
from common import AVAILABLE_YEARS, AGE_LABELS, REPORTS, column_map, load_year, unify_age_code

OUT = REPORTS / "year_selection"
OUT.mkdir(parents=True, exist_ok=True)
METS_VARS = ["waist", "sbp", "dbp", "fbg", "tg", "hdl"]

# E1 ---------------------------------------------------------------------
e1 = []
for y in AVAILABLE_YEARS:
    have = set(column_map(y).values())
    e1.append({"year": y, **{v: ("O" if v in have else "X") for v in METS_VARS}})
e1 = pd.DataFrame(e1)
e1["5요소_모두"] = e1[METS_VARS].eq("O").all(axis=1).map({True: "가능", False: "불가"})
e1.to_csv(OUT / "E1_variable_availability.csv", index=False, encoding="utf-8-sig")

# E2 ---------------------------------------------------------------------
e2 = []
for y in [y for y in AVAILABLE_YEARS if y >= 2009]:
    d = load_year(y, ["sex", "age_code", "tg", "hdl"])
    d["age_code"] = unify_age_code(d["age_code"], y)
    young = d["age_code"].between(5, 8)
    m = d["tg"].notna() & d["hdl"].notna()
    e2.append({
        "year": y,
        "전체_측정률": m.mean(),
        "20~39세_남_측정률": m[young & (d.sex == 1)].mean(),
        "20~39세_여_측정률": m[young & (d.sex == 2)].mean(),
        "20~39세_여_측정인원": int(m[young & (d.sex == 2)].sum()),
    })
e2 = pd.DataFrame(e2)
e2.to_csv(OUT / "E2_lipid_measured_rate_by_year.csv", index=False, encoding="utf-8-sig")

# E3 ---------------------------------------------------------------------
d19 = load_year(2019, ["sex", "age_code", "waist", "sbp", "fbg", "tg", "hdl", "weight", "height"])
d19["measured"] = d19["tg"].notna() & d19["hdl"].notna()
e3 = (d19.pivot_table(index="age_code", columns="sex", values="measured", aggfunc="mean")
      .rename(columns={1: "남", 2: "여"}))
e3.index = e3.index.map(AGE_LABELS)
e3.to_csv(OUT / "E3_2019_measured_rate_by_sex_age.csv", encoding="utf-8-sig")

# E4 ---------------------------------------------------------------------
g = d19[d19.age_code.between(5, 8) & (d19.sex == 1)].copy()
g = g[(g.waist < 999)]
g["bmi"] = g.weight / (g.height / 100) ** 2
e4 = g.groupby("measured").agg(
    인원=("waist", "size"),
    허리둘레_평균=("waist", "mean"),
    복부비만_비율=("waist", lambda s: (s >= 90).mean()),
    수축기혈압_평균=("sbp", "mean"),
    공복혈당_평균=("fbg", "mean"),
    BMI_평균=("bmi", "mean"),
).rename(index={True: "TG·HDL 측정", False: "미측정"})
e4.to_csv(OUT / "E4_2019_men2039_measured_vs_not.csv", encoding="utf-8-sig")

pd.set_option("display.width", 200)
for name, t in [("E1", e1), ("E2", e2.round(3)), ("E3", e3.round(2)), ("E4", e4.round(3))]:
    print(f"\n=== {name} ===\n{t.to_string()}")
