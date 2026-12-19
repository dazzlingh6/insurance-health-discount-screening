"""(5) 결과 해석·강건성 확인 (2026-12-17, 사후 강건성 — P4 판정 H1~H4는 바꾸지 않는다).

R1 다른 대사증후군 정의: IDF 2005 아시아(허리 남≥90·여≥80 필수 + 나머지 4요소 중 2개+), 여성 허리 80(NCEP 3/5),
   비허리 대사이상(허리 순환 없음) → 현행 BMI 규칙 vs 같은 인원 WHtR 성능
R2 남성 2018~2023 재현 (2019 제외: 흡연 코드 1·2뿐) → 같은 성능표
R3 부트스트랩 95% CI (B=200, seed 20261203, 고유 조합 다항 재표집 = 행 재표집 동치, 규칙은 고정)
   : 현행 대비 WHtR의 민감도·특이도·균형정확도 차이 / H2 Cohen's h
R4 반증 검정(음성 대조): 흡연·혈압 통과자 중 무작위 같은 인원, 키 낮은 순 같은 인원(위약),
   성·연령 안에서 허리를 섞은 WHtR(순열), 2009~2017 연도별 재현
출력: reports/robustness/*.csv
"""
import importlib
import numpy as np
import pandas as pd
from common import REPORTS, load_year, bmi_prob

cf = importlib.import_module("09_confirmatory")
ev = importlib.import_module("13_evaluation")
OUT = REPORTS / "robustness"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261203
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)


def same_n(score, ok, N, tie):
    """ok인 사람 중 score 낮은 순으로 N명 선택 (동점은 고정 무작위 순서)."""
    v = np.where(ok, np.asarray(score, float), np.inf)
    idx = np.lexsort((tie, v))[: int(round(N))]
    d = np.zeros(len(v)); d[idx] = 1
    return d


def core_rules(g, permute=False):
    """한 성별 집단 g에 대해 현행 규칙과 같은 인원 대안 규칙들의 개인별 할인 확률."""
    rng = np.random.default_rng(SEED)
    gate = g.gate.to_numpy()
    cur = gate * g.p_bmi.to_numpy()
    N = cur.sum()
    tie = rng.permutation(len(g))
    ok = (gate == 1) & g.whtr_mid.notna().to_numpy() & g.waist.notna().to_numpy()
    out = {"BMI 18.5~25 (현행)": cur,
           "WHtR 낮은 순 (같은 인원)": same_n(g.whtr_mid, ok, N, tie),
           "[대조] 통과자 중 무작위 (같은 인원)": same_n(rng.random(len(g)), gate == 1, N, tie),
           "[위약] 키 낮은 순 (같은 인원)": same_n(g.height, gate == 1, N, tie),
           "[대조] 무작위 (같은 할인율)": np.full(len(g), N / len(g))}
    if permute:
        hmid = (g.waist / g.whtr_mid).to_numpy()  # 구간 중간 키(cm)
        w = g.waist.to_numpy().copy()
        for _, ix in g.groupby("age_code").indices.items():  # 성별 집단 안, 5세 연령 안에서 허리 섞기
            w[ix] = w[ix][rng.permutation(len(ix))]
        out["[순열] 허리 섞은 WHtR (같은 인원)"] = same_n(w / hmid, ok, N, tie)
    return out


def perf(g, outcomes, pop, permute=False, extra=None):
    """성별로 규칙을 만들어 합친 뒤(같은 인원은 성별 안에서 맞춤) 정답별 성능을 계산."""
    rows = []
    parts, gs = [], []
    for s in (1, 2):
        gg = g[g.sex == s]
        if len(gg):
            parts.append(core_rules(gg, permute)); gs.append(gg)
    G = pd.concat(gs)
    R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    for oc_name, y in outcomes(G).items():
        for name, disc in R.items():
            r = ev.metrics(disc, y, name, pop, oc_name)
            if extra: r.update(extra)
            rows.append(r)
    return rows


def outcomes_all(G):
    idf_w = np.where(G.sex == 1, G.waist >= 90, G.waist >= 80)
    other4 = G[["c_bp", "c_glucose", "c_tg", "c_hdl"]].sum(axis=1).to_numpy()
    f80 = G.mets_n.astype(float).to_numpy() - G.c_waist.to_numpy() + idf_w
    return {"대사증후군 (주, NCEP+한국 허리)": G.mets.to_numpy(),
            "IDF 2005 아시아 (허리 필수)": (idf_w & (other4 >= 2)).astype(float),
            "NCEP + 여성 허리 80": (f80 >= 3).astype(float),
            "비허리 대사이상 (허리 없음)": G.nonwaist.to_numpy()}


def outcomes_main(G):
    return {"대사증후군 (주)": G.mets.to_numpy(), "비허리 대사이상": G.nonwaist.to_numpy()}


SHOW = ["대상", "정답", "규칙", "할인율%", "민감도%", "특이도%", "균형정확도%", "놓친 위험군%", "무작위 대비 향상도"]


# ---------------- R1 ----------------
def r1(d17):
    rows = []
    for pop, g in [("전체", d17), ("남", d17[d17.sex == 1]), ("여", d17[d17.sex == 2])]:
        rows += perf(g, outcomes_all, pop)
    t = pd.DataFrame(rows)
    t = t[~t.규칙.str.startswith("[")]
    t.to_csv(OUT / "R1_definitions_2017.csv", index=False, encoding="utf-8-sig")
    # 위험군 유병률(정의별)
    G = d17
    prev = {k: round(100 * v.mean(), 1) for k, v in outcomes_all(G).items()}
    print("\n=== R1 정의별 위험군 비율(2017) ===", prev)
    print(t[SHOW].to_string(index=False))
    pd.Series(prev, name="위험군%").to_csv(OUT / "R1_prevalence_2017.csv", encoding="utf-8-sig")
    return t


# ---------------- R2 ----------------
def load_men(y):
    x = load_year(y, ["sex", "age_code", "height", "weight", "waist", "sbp", "dbp", "fbg", "tg", "hdl", "smk"])
    x = x[x.sex == 1].copy()
    for c in ["waist", "sbp", "dbp", "fbg", "tg", "hdl", "height", "weight", "smk"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x.loc[~x.waist.between(40, 200), "waist"] = np.nan
    x = x.dropna(subset=["waist", "sbp", "dbp", "fbg", "tg", "hdl", "height", "weight", "smk"]).reset_index(drop=True)
    x["c_waist"] = (x.waist >= 90).astype(float)
    x["c_bp"] = ((x.sbp >= 130) | (x.dbp >= 85)).astype(float)
    x["c_glucose"] = (x.fbg >= 100).astype(float)
    x["c_tg"] = (x.tg >= 150).astype(float)
    x["c_hdl"] = (x.hdl < 40).astype(float)
    x["mets"] = (x[["c_waist", "c_bp", "c_glucose", "c_tg", "c_hdl"]].sum(axis=1) >= 3).astype(float)
    x["nonwaist"] = (x[["c_bp", "c_glucose", "c_tg", "c_hdl"]].sum(axis=1) >= 2).astype(float)
    x["gate"] = ((x.smk != 3) & (x.sbp <= 139) & (x.dbp <= 89)).astype(float)
    x["year"] = y
    x["p_bmi"] = bmi_prob(x.height, x.weight, x.year, 18.5, 25.0).to_numpy()
    x["whtr_mid"] = x.waist / (x.height + 2.5)  # 2018~ 내림 구간 → 중간값
    return x


def r2(df):
    rows = perf(df[(df.year == 2017) & (df.sex == 1)], outcomes_main, "남", extra={"연도": 2017})
    for y in [2018, 2020, 2021, 2022, 2023]:
        rows += perf(load_men(y), outcomes_main, "남", extra={"연도": y})
        print(f"R2 {y} 완료")
    t = pd.DataFrame(rows)
    t = t[t.규칙.isin(["BMI 18.5~25 (현행)", "WHtR 낮은 순 (같은 인원)", "[대조] 무작위 (같은 할인율)"])]
    t.to_csv(OUT / "R2_men_2017_2023.csv", index=False, encoding="utf-8-sig")
    print("\n=== R2 남성 2017~2023 (2019 제외) ===")
    print(t[["연도"] + SHOW].to_string(index=False))
    return t


# ---------------- R3 ----------------
def r3(d17):
    rng = np.random.default_rng(SEED)
    rows = []
    for pop, sx in [("전체", None), ("남", 1), ("여", 2)]:
        parts, gs = [], []
        for s in ((1, 2) if sx is None else (sx,)):
            gg = d17[d17.sex == s]; parts.append(core_rules(gg)); gs.append(gg)
        G = pd.concat(gs)
        a = np.concatenate([p["BMI 18.5~25 (현행)"] for p in parts])
        b = np.concatenate([p["WHtR 낮은 순 (같은 인원)"] for p in parts])
        for oc, y in [("대사증후군", G.mets.to_numpy()), ("비허리 대사이상", G.nonwaist.to_numpy())]:
            cell = pd.DataFrame({"a": a, "b": b, "y": y}).value_counts().reset_index(name="n")
            A, B, Y, n = cell.a.to_numpy(), cell.b.to_numpy(), cell.y.to_numpy(), cell.n.to_numpy().astype(float)

            def stat(w):
                def ss(d):
                    sens = (w * (1 - d) * Y).sum() / (w * Y).sum()
                    spec = (w * d * (1 - Y)).sum() / (w * (1 - Y)).sum()
                    return sens, spec, (sens + spec) / 2
                return np.subtract(ss(B), ss(A))
            est = stat(n)
            N = int(n.sum())
            bs = np.array([stat(rng.multinomial(N, n / N).astype(float)) for _ in range(200)])
            for k, lab in enumerate(["민감도 차", "특이도 차", "균형정확도 차"]):
                lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
                rows.append({"대상": pop, "정답": oc, "지표 (WHtR − 현행, %p)": lab, "추정": round(100 * est[k], 2),
                             "95% CI": f"{100 * lo:.2f}~{100 * hi:.2f}", "CI가 0을 넘는가": bool(lo > 0)})
    # H2 Cohen's h (20~39 vs 60+, 성별 안; 남녀 연령표준화)
    cell = d17.groupby(["sex", "age_code", "w_disc", "mets"]).size().reset_index(name="n")
    S, AG, W, M, n = (cell[c].to_numpy() for c in ["sex", "age_code", "w_disc", "mets", "n"])
    n = n.astype(float)

    def hstat(c):
        def rate(mask): return (c * W * M)[mask].sum() / (c * W)[mask].sum()
        out = []
        for s in (1, 2):
            out.append(cf.cohen_h(rate((S == s) & (AG >= 5) & (AG <= 8)), rate((S == s) & (AG >= 13))))
        ages = np.arange(5, 19)
        std = np.array([(c * W)[AG == a].sum() for a in ages])
        rm = np.array([rate((S == 1) & (AG == a)) for a in ages]); rf = np.array([rate((S == 2) & (AG == a)) for a in ages])
        out.append(cf.cohen_h((rm * std).sum() / std.sum(), (rf * std).sum() / std.sum()))
        return np.array(out)
    est = hstat(n); N = int(n.sum())
    bs = np.array([hstat(rng.multinomial(N, n / N).astype(float)) for _ in range(200)])
    for k, lab in enumerate(["H2ⓑ 남 20~39 vs 60+", "H2ⓑ 여 20~39 vs 60+", "H2ⓐ 남 vs 여 (연령표준화)"]):
        lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
        rows.append({"대상": lab, "정답": "대사증후군", "지표 (WHtR − 현행, %p)": "Cohen h", "추정": round(est[k], 3),
                     "95% CI": f"{lo:.3f}~{hi:.3f}", "CI가 0을 넘는가": bool(min(abs(lo), abs(hi)) >= 0.2) if k < 2 else None})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "R3_bootstrap_2017.csv", index=False, encoding="utf-8-sig")
    print("\n=== R3 부트스트랩 (Cohen h 행의 마지막 열은 'CI 전체가 |h|≥0.2인가') ===")
    print(t.to_string(index=False))
    return t


# ---------------- R4 ----------------
def r4(df, d17):
    rows = []
    for pop, g in [("전체", d17), ("남", d17[d17.sex == 1]), ("여", d17[d17.sex == 2])]:
        rows += perf(g, outcomes_main, pop, permute=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "R4_falsification_2017.csv", index=False, encoding="utf-8-sig")
    print("\n=== R4 반증 검정 (2017) ===")
    print(t[SHOW].to_string(index=False))
    # 연도별 재현
    yr = []
    for y in range(2009, 2018):
        for pop, sx in [("남", 1), ("여", 2)]:
            g = df[(df.year == y) & (df.sex == sx)]
            for r in perf(g, outcomes_main, pop, extra={"연도": y}):
                if r["규칙"] in ("BMI 18.5~25 (현행)", "WHtR 낮은 순 (같은 인원)"):
                    yr.append(r)
    t2 = pd.DataFrame(yr)
    p = t2.pivot_table(index=["연도", "대상", "정답"], columns="규칙", values="균형정확도%").reset_index()
    p["WHtR − 현행 (균형정확도 %p)"] = (p["WHtR 낮은 순 (같은 인원)"] - p["BMI 18.5~25 (현행)"]).round(1)
    t2.to_csv(OUT / "R4_yearly_2009_2017.csv", index=False, encoding="utf-8-sig")
    p.to_csv(OUT / "R4_yearly_diff.csv", index=False, encoding="utf-8-sig")
    print("\n=== R4 연도별 재현: 균형정확도 차 ===")
    print(p.to_string(index=False))
    return t, p


def main():
    df = cf.load()
    d17 = df[df.year == 2017].reset_index(drop=True)
    r1(d17)
    r3(d17)
    r4(df, d17)
    r2(df)


if __name__ == "__main__":
    main()
