"""위험군이 아닌 사람(2017)이 할인을 못 받는 이유 분해: 흡연 / 혈압 / BMI (2026-12-11, 사후).
BMI 제외는 흡연·혈압 통과자 중 P(BMI 범위 밖)의 합 (확률 가중, D1)."""
import importlib
import pandas as pd
from common import REPORTS
cf = importlib.import_module("09_confirmatory")
d = cf.load()
d = d[d.year == 2017]
rows = []
for lab, g in [("전체", d), ("남", d[d.sex == 1]), ("여", d[d.sex == 2])]:
    n = g[g.mets == 0]; N = len(n)
    smk = (n.smk == 3).sum() / N
    ns = n[n.smk != 3]; bp = ((ns.sbp > 139) | (ns.dbp > 89)).sum() / N
    gate = n[n.gate == 1]
    rows.append({"대상": lab, "위험군 아닌 사람": N, "할인%": round(100 * gate.p_bmi.sum() / N, 1), "흡연 제외%": round(100 * smk, 1),
                 "혈압 제외%": round(100 * bp, 1), "BMI 제외%": round(100 * (1 - gate.p_bmi).sum() / N, 1)})
t = pd.DataFrame(rows); print(t.to_string(index=False))
(REPORTS / "evaluation").mkdir(exist_ok=True)
t.to_csv(REPORTS / "evaluation" / "E_nonrisk_exclusion_2017.csv", index=False, encoding="utf-8-sig")
