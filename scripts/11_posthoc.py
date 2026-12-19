"""사후 추가 분석 (2026-12-10) — 확증 분석 판정 이후 제기된 두 반론에 대한 보조 분석. 판정은 바꾸지 않는다.

P1 무작위 기준선: "BMI 기준이면 사각지대는 당연하다" → 같은 비율을 무작위로 할인했을 때 놓치는 위험군과 비교
P2 가입 연령 제한: "공단 수검자 ≠ 보험 가입 신청자(고령 포함)" → 20~59 / 20~64 / 20~69세로 제한해 H1·H2ⓑ·H4 재계산
정의·코드는 09_confirmatory.py를 그대로 재사용한다.
출력: reports/posthoc/*.csv, run_log.txt
"""
import importlib
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

cf = importlib.import_module("09_confirmatory")
from common import REPORTS

OUT = REPORTS / "posthoc"
OUT.mkdir(parents=True, exist_ok=True)
pct, wprop, cohen_h = cf.pct, cf.wprop, cf.cohen_h

# 연령대코드(2014 체계): 5=20~24 … 12=55~59, 13=60~64, 14=65~69
AGE_RANGES = {"전체(20세+)": (5, 18), "20~69세": (5, 14), "20~64세": (5, 13), "20~59세": (5, 12)}


def random_baseline(df):
    """연도·성별: 할인 대상 비율(=무작위 할인 시 놓친 위험군 기댓값) vs 현행 규칙의 놓친 위험군."""
    rows = []
    for (y, sx), d in df.groupby(["year", df.sex.map({1: "남", 2: "여"})]):
        rows.append(_baseline_row(d, y, sx))
    for y, d in df.groupby("year"):
        rows.append(_baseline_row(d, y, "전체"))
    t = pd.DataFrame(rows).sort_values(["성별", "year"])
    t.to_csv(OUT / "P1_random_baseline.csv", index=False, encoding="utf-8-sig")
    return t


def _baseline_row(d, y, sx):
    base = d.w_disc.mean()  # 무작위로 같은 비율을 할인하면 위험군 중 할인 비율의 기댓값
    m = d[d.mets == 1]
    p, lo, hi, _ = wprop(m.w_disc, np.ones(len(m)))
    return {"year": y, "성별": sx, "무작위 기준선%(할인 대상 비율)": pct(base, 1), "현행 놓친 위험군%": pct(p, 2),
            "현행/무작위": round(p / base, 3)}


def practical(d_all, d_gate, sx, lab, seed=20261203):
    """09 h4_practical과 같은 방식 + 흡연·혈압 통과자 중 무작위 N명 기준선."""
    g = d_gate[d_gate.sex == sx].sample(frac=1, random_state=seed)
    sel_bmi = g.bmi_mid.between(18.5, 25, inclusive="left")
    N = int(sel_bmi.sum())
    M = d_all[d_all.sex == sx].mets.sum()
    rows = []
    for name, sel in [("BMI 18.5~25 (현행)", sel_bmi), ("WHtR 낮은 순 N명", g.whtr_mid.rank(method="first") <= N),
                      ("WHtR < 0.5 규칙", g.whtr_mid < 0.5)]:
        s = g[sel]
        rows.append({"성별": lab, "규칙": name, "할인 인원": len(s), "놓친 위험군%": pct(s.mets.sum() / M, 2),
                     "할인대상중비허리대사이상%": pct(s.nonwaist.mean(), 2)})
    rows.append({"성별": lab, "규칙": "무작위 N명 (흡연·혈압 통과자 중, 기댓값)", "할인 인원": N,
                 "놓친 위험군%": pct(N / len(g) * g.mets.sum() / M, 2), "할인대상중비허리대사이상%": pct(g.nonwaist.mean(), 2)})
    return rows


def auc_diff(g, B=0, seed=20261203):
    rng = np.random.default_rng(seed)
    y, a, b = g.nonwaist.to_numpy(), g.bmi_mid.to_numpy(), g.whtr_mid.to_numpy()
    d0 = roc_auc_score(y, b) - roc_auc_score(y, a)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        bs.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    if not bs:
        return round(d0, 4), "부트스트랩 생략(시간 제약)"
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return round(d0, 4), f"{lo:.4f}~{hi:.4f}"


def age_restricted(df):
    d17 = df[df.year == 2017]
    h1r, h2r, h4r, aucr = [], [], [], []
    for name, (a0, a1) in AGE_RANGES.items():
        d = d17[d17.age_code.between(a0, a1)]
        m = d[d.mets == 1]
        p, lo, hi, _ = wprop(m.w_disc, np.ones(len(m)))
        h1r.append({"연령 범위": name, "위험군 수": len(m), "놓친 위험군%": pct(p, 2), "CI": f"{pct(lo, 2)}~{pct(hi, 2)}",
                    "H1 기준(CI하한>30%)": "초과" if lo > .30 else "미달", "무작위 기준선%": pct(d.w_disc.mean(), 1),
                    "남 놓친%": pct(wprop(m[m.sex == 1].w_disc, np.ones((m.sex == 1).sum()))[0], 2),
                    "여 놓친%": pct(wprop(m[m.sex == 2].w_disc, np.ones((m.sex == 2).sum()))[0], 2)})
        old_lo = 13 if a1 >= 13 else 11  # 60세 이상이 없으면 50~59세를 고령 대조로
        old_lab = f"{(old_lo - 1) * 5}~{(a1 - 1) * 5 + 4 if a1 < 18 else '85+'}세"
        for sx, lab in [(1, "남"), (2, "여")]:
            r = lambda g: (g.w_disc * g.mets).sum() / g.w_disc.sum()
            yv = r(d[(d.sex == sx) & d.age_code.between(5, 8)])
            ov = r(d[(d.sex == sx) & d.age_code.between(old_lo, a1)])
            h2r.append({"연령 범위": name, "비교": f"{lab} 20~39세 vs {old_lab}", "20~39세%": pct(yv, 2),
                        "고령%": pct(ov, 2), "Cohen h": round(abs(cohen_h(yv, ov)), 3)})
        dd = d.dropna(subset=["bmi_mid", "waist", "whtr_mid"])
        for sx, lab in [(1, "남"), (2, "여")]:
            for row in practical(dd, dd[dd.gate == 1], sx, lab):
                h4r.append({"연령 범위": name, **row})
            diff, ci = auc_diff(dd[dd.sex == sx])
            aucr.append({"연령 범위": name, "성별": lab, "WHtR−BMI AUC": diff, "부트스트랩 95% CI": ci,
                         "H4 기준(≥0.03)": "충족" if diff >= .03 else "미달"})
    out = {"P2_H1_age": h1r, "P2_H2_age": h2r, "P2_H4_practical_age": h4r, "P2_H4_auc_age": aucr}
    for k, v in out.items():
        pd.DataFrame(v).to_csv(OUT / f"{k}.csv", index=False, encoding="utf-8-sig")
    return {k: pd.DataFrame(v) for k, v in out.items()}


def main():
    log = open(OUT / "run_log.txt", "w", encoding="utf-8")
    sys.stdout = type("T", (), {"write": lambda s, x: (sys.__stdout__.write(x), log.write(x)), "flush": lambda s: None})()
    pd.set_option("display.width", 200)
    df = cf.load()
    print("\n=== P1 무작위 기준선 ===")
    t = random_baseline(df)
    print(t[t.year == 2017].to_string(index=False))
    print(f"현행/무작위 비율 범위(전체, 2009~17): {t[t.성별 == '전체']['현행/무작위'].min()}~{t[t.성별 == '전체']['현행/무작위'].max()}")
    print("\n=== P2 가입 연령 제한 (2017) ===")
    for k, v in age_restricted(df).items():
        print(f"\n[{k}]\n{v.to_string(index=False)}")


if __name__ == "__main__":
    main()
