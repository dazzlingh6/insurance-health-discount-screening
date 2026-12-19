"""(5) 실행 가능한 고정 기준값 규칙 (2026-12-17, 사후).

'같은 인원 WHtR 낮은 순'은 신청자를 줄 세워야 해서 보험사가 그대로 쓸 수 없다. 그래서 고정 기준값으로 바꾼다.
- 기준값 c(성별·연령범위별): **전년도(y−1)** 검진 인구에서 '흡연·혈압 통과자 중 WHtR < c' 인원이
  현행 BMI 규칙의 기대 할인 인원과 같아지는 값. 이 값을 **다음 해(y)** 에 고정 적용한다
  (기준값을 정한 데이터와 평가 데이터가 다르다 = 시간 분할 표본 밖 검증).
- 참고 규칙: 문헌 기준값 WHtR < 0.5 (Ashwell 2012).
- 2017 결과에 대해 현행 대비 차이의 부트스트랩 95% CI (B=200, seed 20261203, 규칙 고정, 고유 조합 다항 재표집).
출력: reports/robustness/T_*.csv
"""
import importlib
import numpy as np
import pandas as pd
from common import REPORTS

cf = importlib.import_module("09_confirmatory")
ev = importlib.import_module("13_evaluation")
OUT = REPORTS / "robustness"
SEED = 20261203
AGES = {"전체 연령": (5, 18), "20~64세": (5, 13)}
pd.set_option("display.width", 250)


def cutoff(g):
    """g(한 해·한 성별·연령범위)에서 현행 규칙 기대 할인 인원과 같은 인원이 되는 WHtR 기준값."""
    N = int(round((g.gate * g.p_bmi).sum()))
    v = np.sort(g.loc[(g.gate == 1) & g.whtr_mid.notna(), "whtr_mid"].to_numpy())
    return float(v[N - 1]) + 1e-9 if N <= len(v) else np.inf  # '< c'로 N명 포함 (동점은 같이 포함)


def rules(g, c):
    ok = (g.gate == 1) & g.whtr_mid.notna()
    return {"BMI 18.5~25 (현행)": (g.gate * g.p_bmi).to_numpy(),
            "WHtR < 전년도 기준값": (ok & (g.whtr_mid < c)).astype(float).to_numpy(),
            "WHtR < 0.5 (문헌)": (ok & (g.whtr_mid < 0.5)).astype(float).to_numpy()}


def main():
    df = cf.load()
    rows, cuts = [], []
    for sx, lab in [(1, "남"), (2, "여")]:
        for an, (a0, a1) in AGES.items():
            sub = df[(df.sex == sx) & df.age_code.between(a0, a1)]
            by = {y: sub[sub.year == y] for y in range(2009, 2018)}
            for y in range(2010, 2018):
                c = cutoff(by[y - 1])
                cuts.append({"성별": lab, "연령": an, "기준값 산출 연도": y - 1, "적용 연도": y, "WHtR 기준값": round(c, 4)})
                g = by[y]
                for oc, col in [("대사증후군", "mets"), ("비허리 대사이상", "nonwaist")]:
                    for name, d in rules(g, c).items():
                        r = ev.metrics(d, g[col], name, f"{lab} {an}", oc); r["적용 연도"] = y
                        rows.append(r)
    t = pd.DataFrame(rows); C = pd.DataFrame(cuts)
    t.to_csv(OUT / "T_threshold_rule_2010_2017.csv", index=False, encoding="utf-8-sig")
    C.to_csv(OUT / "T_cutoffs.csv", index=False, encoding="utf-8-sig")
    show = ["적용 연도", "대상", "정답", "규칙", "할인율%", "민감도%", "특이도%", "놓친 위험군%", "균형정확도%"]
    print(C[C["적용 연도"] == 2017].to_string(index=False))
    print(t[t["적용 연도"] == 2017][show].to_string(index=False))
    # 연도별: 기준값 규칙이 현행을 지배(민감도·특이도 모두 ↑)했는가
    p = t[t.규칙 != "WHtR < 0.5 (문헌)"].pivot_table(index=["적용 연도", "대상", "정답"], columns="규칙",
                                                    values=["민감도%", "특이도%", "할인율%"])
    dom = pd.DataFrame({"민감도 차": (p["민감도%"]["WHtR < 전년도 기준값"] - p["민감도%"]["BMI 18.5~25 (현행)"]).round(1),
                        "특이도 차": (p["특이도%"]["WHtR < 전년도 기준값"] - p["특이도%"]["BMI 18.5~25 (현행)"]).round(1),
                        "할인율 차": (p["할인율%"]["WHtR < 전년도 기준값"] - p["할인율%"]["BMI 18.5~25 (현행)"]).round(1)})
    dom["지배"] = (dom["민감도 차"] > 0) & (dom["특이도 차"] > 0)
    dom.reset_index().to_csv(OUT / "T_yearly_dominance.csv", index=False, encoding="utf-8-sig")
    print(dom.groupby(["대상", "정답"]).agg(지배_연도수=("지배", "sum"), 민감도차_min=("민감도 차", "min"), 민감도차_max=("민감도 차", "max"),
                                          특이도차_min=("특이도 차", "min"), 특이도차_max=("특이도 차", "max"),
                                          할인율차_min=("할인율 차", "min"), 할인율차_max=("할인율 차", "max")).to_string())
    # 2017 부트스트랩 CI (규칙 고정)
    rng = np.random.default_rng(SEED)
    bs_rows = []
    for sx, lab in [(1, "남"), (2, "여")]:
        for an, (a0, a1) in AGES.items():
            g = df[(df.year == 2017) & (df.sex == sx) & df.age_code.between(a0, a1)]
            c = C[(C.성별 == lab) & (C.연령 == an) & (C["적용 연도"] == 2017)]["WHtR 기준값"].iloc[0]
            R = rules(g, c)
            for oc, col in [("대사증후군", "mets"), ("비허리 대사이상", "nonwaist")]:
                cell = pd.DataFrame({"a": R["BMI 18.5~25 (현행)"], "b": R["WHtR < 전년도 기준값"], "y": g[col].to_numpy()}).value_counts().reset_index(name="n")
                A, B, Y, n = cell.a.to_numpy(), cell.b.to_numpy(), cell.y.to_numpy(), cell.n.to_numpy().astype(float)

                def stat(w):
                    miss = lambda d: (w * d * Y).sum() / (w * Y).sum()          # 위험군이 할인을 받는 비율
                    spec = lambda d: (w * d * (1 - Y)).sum() / (w * (1 - Y)).sum()  # 위험군이 아닌 사람이 할인을 받는 비율
                    return np.array([miss(B) - miss(A), spec(B) - spec(A)])
                est = stat(n); N = int(n.sum())
                bs = np.array([stat(rng.multinomial(N, n / N).astype(float)) for _ in range(200)])
                for k, lab2 in enumerate(["위험군이 할인을 받는 비율 차", "위험군이 아닌 사람이 할인을 받는 비율 차"]):
                    lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
                    bs_rows.append({"대상": f"{lab} {an}", "정답": oc, "지표 (기준값 규칙 − 현행, %p)": lab2,
                                    "추정": round(100 * est[k], 2), "95% CI": f"{100 * lo:.2f}~{100 * hi:.2f}"})
    b = pd.DataFrame(bs_rows)
    b.to_csv(OUT / "T_bootstrap_2017.csv", index=False, encoding="utf-8-sig")
    print(b.to_string(index=False))


if __name__ == "__main__":
    main()
