"""사후 분석 P2 — 가입 연령 제한 AUC 차이(WHtR−BMI)의 부트스트랩 95% CI.
11_posthoc.py와 같은 정의(2017, 결과=비허리 대사이상, BMI·WHtR 중간값), B=200, seed 20261203.
행 단위 재표집과 동치인 방식: (BMI, WHtR, 결과) 고유 조합의 인원수를 다항분포로 재표집 → 가중 AUC."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import PROCESSED, REPORTS

def wauc(x, y, w):
    u, inv = np.unique(x, return_inverse=True)
    pos = np.bincount(inv, w * y, len(u)); neg = np.bincount(inv, w * (1 - y), len(u))
    return ((np.cumsum(neg) - neg) * pos + 0.5 * neg * pos).sum() / (pos.sum() * neg.sum())

df = pd.read_parquet(PROCESSED / "health_2009_2017.parquet", columns=["year","sex","age_code","c_bp","c_glucose","c_tg","c_hdl","mets","smk","sbp","dbp","height","bmi_mid","whtr_mid","waist"])
d = df[(df.year == 2017) & df.mets.notna() & df.smk.notna() & df.sbp.notna() & df.dbp.notna() & df.height.notna()].dropna(subset=["bmi_mid","waist","whtr_mid"]).copy()
d["y"] = (d[["c_bp","c_glucose","c_tg","c_hdl"]].astype(float).sum(axis=1) >= 2).astype(float)
rows = []
for name, (a0, a1) in {"전체(20세+)": (5, 18), "20~69세": (5, 14), "20~64세": (5, 13), "20~59세": (5, 12)}.items():
    for sx, lab in [(1, "남"), (2, "여")]:
        g = d[(d.sex == sx) & d.age_code.between(a0, a1)]
        cell = g.groupby(["bmi_mid", "whtr_mid", "y"]).size().reset_index(name="n")
        b, h, yy, n = cell.bmi_mid.to_numpy(), cell.whtr_mid.to_numpy(), cell.y.to_numpy(), cell.n.to_numpy().astype(float)
        d0 = roc_auc_score(g.y, g.whtr_mid) - roc_auc_score(g.y, g.bmi_mid)
        rng = np.random.default_rng(20261203); N = int(n.sum())
        bs = [wauc(h, yy, w) - wauc(b, yy, w) for w in (rng.multinomial(N, n / N).astype(float) for _ in range(200))]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        v = "충족(지지)" if d0 >= .03 else ("부분(0~0.03, CI>0)" if lo > 0 else "미달")
        rows.append({"연령 범위": name, "성별": lab, "WHtR−BMI AUC": round(d0, 4), "부트스트랩 95% CI": f"{lo:.4f}~{hi:.4f}", "H4 기준": v})
t = pd.DataFrame(rows); print(t.to_string(index=False))
t.to_csv(REPORTS / "posthoc" / "P2_H4_auc_age.csv", index=False, encoding="utf-8-sig")
