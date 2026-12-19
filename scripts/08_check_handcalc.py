"""사용자가 채운 docs/EDA_손계산시트.csv를 전처리 결과와 대조한다 (V3).

1) 시트의 원자료 값이 parquet의 같은 행과 일치하는지 → 행 연결·컬럼 매핑 검증
2) [손] 칸이 코드 결과와 일치하는지 → 사용자 손계산 vs 코드 (불일치는 누가 틀렸는지 함께 따져 본다)
BMI 중간값은 연도별 코딩 반영(2014·2015 올림 → 값-2.5, 그 외 내림 → 값+2.5).
"""
import numpy as np
import pandas as pd
from common import ROOT, PROCESSED

s = pd.read_csv(ROOT / "docs" / "EDA_손계산시트.csv", encoding="utf-8-sig")
df = pd.read_parquet(PROCESSED / "health_2009_2017.parquet")
gi = (s.연도 - 2009) * 1_000_000 + s.원자료_행번호
p = df.loc[gi].reset_index(drop=True)

link = pd.DataFrame({k: np.isclose(s[k].astype(float), p[v].astype(float), equal_nan=True)
                     for k, v in [("신장", "height"), ("체중", "weight"), ("수축기", "sbp"), ("공복혈당", "fbg")]})
print("원자료-전처리 행 연결 일치:", bool(link.all().all()))

sh = np.where(p.year.isin([2014, 2015]), -2.5, 2.5)
code = pd.DataFrame({
    "[손]연령_통일코드": p.age_code, "[손]BMI_하한값": p.bmi.round(1),
    "[손]BMI_중간값": ((p.weight + sh) / ((p.height + sh) / 100) ** 2).round(1),
    "[손]복부비만": p.c_waist.astype(float), "[손]혈압": p.c_bp.astype(float), "[손]혈당": p.c_glucose.astype(float),
    "[손]중성지방": p.c_tg.astype(float), "[손]저HDL": p.c_hdl.astype(float), "[손]요소개수": p.mets_n.astype(float),
})
rows = []
for c in code:
    hand = pd.to_numeric(s[c], errors="coerce")
    for i in range(len(s)):
        if pd.isna(hand[i]):
            continue
        ok = abs(hand[i] - code[c][i]) <= (0.1 if "BMI" in c else 0)
        rows.append({"사례": s.사례[i], "항목": c, "손계산": hand[i], "코드": code[c][i], "일치": ok})
r = pd.DataFrame(rows)
if r.empty:
    print("[손] 칸이 비어 있습니다. 채운 뒤 다시 실행하세요.")
else:
    print(f"일치 {r.일치.sum()}/{len(r)}")
    print(r[~r.일치].to_string() if (~r.일치).any() else "불일치 없음")
    r.to_csv(ROOT / "reports" / "eda" / "V3_handcalc_check.csv", index=False, encoding="utf-8-sig")
