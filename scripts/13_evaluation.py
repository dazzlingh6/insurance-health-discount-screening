"""성능 평가 (2026-12-11) — 할인 규칙을 '위험군 선별기'로 보고 같은 잣대로 채점한다.

선별 결정: 할인 거부 = "위험하다고 판정"(양성), 할인 = "건강하다고 판정"(음성)
정답(Y): ① 대사증후군 위험군(5요소 중 3개+) ② 비허리 대사이상(허리 뺀 4요소 중 2개+, 순환 없는 정답)
지표: 민감도(위험군을 거부한 비율 = 1 − 놓친 위험군), 특이도(비위험군에게 할인한 비율), PPV(거부자 중 위험군),
      NPV(할인 대상 중 비위험군), 할인율, 무작위 대비 향상도(놓친 위험군_무작위 ÷ 놓친 위험군_규칙)
규칙: BMI 범위 5종(확률 가중), 같은 인원 WHtR·허리, WHtR<0.5, 무작위(같은 할인율). 2017, 전체·성별·20~64세.
출력: reports/evaluation/*.csv
"""
import importlib
import numpy as np
import pandas as pd
from common import REPORTS, bmi_prob

cf = importlib.import_module("09_confirmatory")
OUT = REPORTS / "evaluation"
OUT.mkdir(parents=True, exist_ok=True)


def metrics(disc, y, name, pop, outcome):
    """disc: 개인별 할인 확률(0~1), y: 정답 0/1."""
    disc, y = np.asarray(disc, float), np.asarray(y, float)
    fn = (disc * y).sum()            # 위험군인데 할인 (놓침)
    tp = ((1 - disc) * y).sum()      # 위험군을 거부
    tn = (disc * (1 - y)).sum()      # 비위험군에게 할인
    fp = ((1 - disc) * (1 - y)).sum()
    rate = disc.mean()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    miss = 1 - sens
    return {"대상": pop, "정답": outcome, "규칙": name, "할인율%": round(100 * rate, 1),
            "민감도%": round(100 * sens, 1), "특이도%": round(100 * spec, 1),
            "PPV%(거부자 중 위험군)": round(100 * tp / (tp + fp), 1),
            "NPV%(할인 대상 중 비위험군)": round(100 * tn / (tn + fn), 1),
            "놓친 위험군%": round(100 * miss, 1),
            "무작위 대비 향상도": round(rate / miss, 2) if miss > 0 else None,
            "균형정확도%": round(50 * (sens + spec), 1)}


def rules_for(g):
    """g: 한 집단(2017). 규칙별 개인 할인 확률을 돌려준다."""
    gate = g.gate.to_numpy()
    out = {}
    for lo, hi, lab in [(18.5, 25.0, "BMI 18.5~25 (현행·주 기준)"), (17.0, 26.0, "BMI 17~26 (삼성)"),
                        (18.0, 26.9, "BMI 18~26.9 (교보)"), (20.0, 27.9, "BMI 20~27.9 (4개사)"),
                        (18.5, 22.9, "BMI 18.5~22.9 (의학적 정상)")]:
        out[lab] = gate * bmi_prob(g.height, g.weight, g.year, lo, hi).to_numpy()
    N = out["BMI 18.5~25 (현행·주 기준)"].sum()  # 현행 규칙의 기대 할인 인원
    ok = (gate == 1) & g.whtr_mid.notna().to_numpy() & g.waist.notna().to_numpy()
    order = np.random.default_rng(20261203).permutation(len(g))  # 동점 처리
    for col, lab in [("whtr_mid", "WHtR 낮은 순 (같은 인원)"), ("waist", "허리둘레 낮은 순 (같은 인원)")]:
        v = g[col].to_numpy().astype(float)
        idx = np.lexsort((order, np.where(ok, v, np.inf)))[: int(round(N))]
        d = np.zeros(len(g)); d[idx] = 1
        out[lab] = d
    out["WHtR < 0.5 (+비흡연·혈압)"] = (ok & (g.whtr_mid.to_numpy() < 0.5)).astype(float)
    out["무작위 (같은 할인율)"] = np.full(len(g), N / len(g))
    return out


def main():
    df = cf.load()
    d17 = df[df.year == 2017]
    rows = []
    pops = {"전체": d17, "남": d17[d17.sex == 1], "여": d17[d17.sex == 2],
            "20~64세 전체": d17[d17.age_code.between(5, 13)],
            "20~64세 남": d17[(d17.sex == 1) & d17.age_code.between(5, 13)],
            "20~64세 여": d17[(d17.sex == 2) & d17.age_code.between(5, 13)]}
    for pop, g in pops.items():
        if pop in ("전체", "20~64세 전체"):  # 성별 규칙(같은 인원)을 성별로 만들어 합친다
            parts = [rules_for(g[g.sex == s]) for s in (1, 2)]
            gg = pd.concat([g[g.sex == 1], g[g.sex == 2]])
            R = {k: np.concatenate([parts[0][k], parts[1][k]]) for k in parts[0]}
        else:
            gg, R = g, rules_for(g)
        for oc, col in [("대사증후군", "mets"), ("비허리 대사이상", "nonwaist")]:
            for name, disc in R.items():
                rows.append(metrics(disc, gg[col], name, pop, oc))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "E_rule_performance_2017.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    show = ["대상", "정답", "규칙", "할인율%", "민감도%", "특이도%", "PPV%(거부자 중 위험군)", "NPV%(할인 대상 중 비위험군)", "무작위 대비 향상도", "균형정확도%"]
    print(t[show].to_string(index=False))


if __name__ == "__main__":
    main()
