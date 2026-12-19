"""확증 분석 — docs/가설설정.md의 정의·판정 기준(8절 수정 이력, 운영 세부 포함)을 그대로 적용한다.

H1 사각지대 크기 / H2 위치 / H3 20~39세 추이 / H4 대안 지표 + 민감도(BMI 범위 4종, 하한값 BMI, 위험군 2개 이상,
남성 2018~23, D2 2014·15 제외, D3 혈압 제외, D4 숨은 흡연자 경계, D5 비허리 대사이상)
출력: reports/confirmatory/*.csv, fig/*.png
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import PROCESSED, REPORTS, load_year, unify_age_code, bmi_prob, bmi_mid

OUT = REPORTS / "confirmatory"
FIG = OUT / "fig"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "lines.linewidth": 2,
                     "figure.dpi": 130})
C1, C2, C3, GRAY = "#257de0", "#f47230", "#00b894", "#999999"
YEARS = list(range(2009, 2018))
Z = 1.959964
RESULTS = []  # 판정 요약


def judge(h, metric, value, ci, rule, verdict):
    RESULTS.append({"가설": h, "지표": metric, "값": value, "95% CI": ci, "판정 기준": rule, "판정": verdict})
    print(f"[{h}] {metric}: {value} {ci} → {verdict}")


def wprop(event, w):
    """확률 가중 비율, 95% CI (유효표본 정규근사). event는 0~1 값 가능."""
    event, w = np.asarray(event, float), np.asarray(w, float)
    m = ~np.isnan(event) & ~np.isnan(w)
    event, w = event[m], w[m]
    sw = w.sum()
    p = (w * event).sum() / sw
    neff = sw ** 2 / (w ** 2).sum()
    se = np.sqrt(p * (1 - p) / neff)
    return p, p - Z * se, p + Z * se, neff


def cohen_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def pct(x, d=1):
    return round(100 * x, d)


def load():
    cols = ["year", "sex", "age_code", "sido", "height", "weight", "waist", "sbp", "dbp", "smk",
            "c_waist", "c_bp", "c_glucose", "c_tg", "c_hdl", "mets_n", "mets", "bmi", "bmi_mid", "whtr_mid"]
    df = pd.read_parquet(PROCESSED / "health_2009_2017.parquet", columns=cols)
    df = df[df.mets.notna() & df.smk.notna() & df.sbp.notna() & df.dbp.notna() & df.height.notna()].copy()
    for c in ["c_waist", "c_bp", "c_glucose", "c_tg", "c_hdl", "mets"]:
        df[c] = df[c].astype(float)
    # D5·H4: 허리 뺀 4요소 중 2개 이상 / D3: 혈압 뺀 4요소 중 2개 이상
    df["nonwaist"] = (df[["c_bp", "c_glucose", "c_tg", "c_hdl"]].sum(axis=1) >= 2).astype(float)
    df["nonbp"] = (df[["c_waist", "c_glucose", "c_tg", "c_hdl"]].sum(axis=1) >= 2).astype(float)
    df["mets2"] = (df.mets_n >= 2).astype(float)
    df["gate"] = ((df.smk != 3) & (df.sbp <= 139) & (df.dbp <= 89)).astype(float)  # 비흡연 + 혈압
    df["p_bmi"] = bmi_prob(df.height, df.weight, df.year, 18.5, 25.0).to_numpy()
    df["w_disc"] = df.gate * df.p_bmi  # 할인 대상 확률 (D1)
    print(f"분석 대상 {len(df):,}행")
    return df


# ======================= H1 =======================
def h1(df):
    rows = []
    for y, d in df.groupby("year"):
        m = d[d.mets == 1]
        p, lo, hi, _ = wprop(m.w_disc, np.ones(len(m)))
        a, alo, ahi, _ = wprop(d.mets, d.w_disc)
        b, blo, bhi, _ = wprop(d.nonwaist, d.w_disc)
        rows.append({"year": y, "위험군 수": len(m), "주지표_위험군중할인대상%": pct(p, 2), "CI하한": pct(lo, 2), "CI상한": pct(hi, 2),
                     "보조_할인대상중위험군%": pct(a, 2), "보조CI": f"{pct(alo, 2)}~{pct(ahi, 2)}",
                     "D5_할인대상중비허리대사이상%": pct(b, 2), "할인대상 비율%": pct(d.w_disc.mean(), 1)})
    t = pd.DataFrame(rows).set_index("year")
    t.to_csv(OUT / "H1_by_year.csv", encoding="utf-8-sig")
    r = t.loc[2017]
    judge("H1", "2017 위험군 중 할인 대상 비율(놓친 위험군)", f"{r['주지표_위험군중할인대상%']}%",
          f"[{r.CI하한}, {r.CI상한}]", "CI 하한 > 30%", "지지" if r.CI하한 > 30 else "기각")
    # 선행연구 비교: BMI 18.5~22.9, 30~64세, 2016~17 (박은옥 2020: 9.8%)
    d = df[df.year.isin([2016, 2017]) & df.age_code.between(7, 13)]
    w = bmi_prob(d.height, d.weight, d.year, 18.5, 23.0)
    p, lo, hi, _ = wprop(d.mets, w)
    pd.DataFrame([{"비교": "BMI 18.5~22.9, 30~64세, 2016~17 대사증후군", "본 데이터%": pct(p, 2),
                   "CI": f"{pct(lo, 2)}~{pct(hi, 2)}", "박은옥 2020 (국건영 2016~18)%": 9.8}]
                 ).to_csv(OUT / "H1_compare_park2020.csv", index=False, encoding="utf-8-sig")
    print(f"  선행연구 비교: BMI 18.5~22.9 30~64세 위험군 {pct(p, 2)}% (박은옥 9.8%)")
    return t


def h1_sensitivity(df):
    d = df[df.year == 2017]
    rows = []

    def add(name, disc_w, risk):
        m = risk == 1
        p, lo, hi, _ = wprop(disc_w[m], np.ones(m.sum()))
        a, *_ = wprop(risk, disc_w)
        rows.append({"분석": name, "주지표%": pct(p, 2), "CI": f"{pct(lo, 2)}~{pct(hi, 2)}",
                     "판정(CI하한>30)": "지지" if lo > .30 else "기각", "할인대상중위험군%": pct(a, 2)})

    add("주 분석: BMI 18.5~25, 확률 가중", d.w_disc, d.mets)
    for lo_, hi_, lab in [(17.0, 26.0, "삼성 17~26"), (18.0, 26.9, "교보·알리안츠 18~26.9"),
                          (20.0, 27.9, "4개사 20~27.9"), (18.5, 22.9, "의학적 정상 18.5~22.9")]:
        add(f"BMI {lab}", d.gate * bmi_prob(d.height, d.weight, d.year, lo_, hi_ + (0.1 if hi_ % 1 else 0)).to_numpy(), d.mets)
    add("D1 민감도: 하한값 BMI (기존 정의)", d.gate * d.bmi.between(18.5, 25, inclusive="left"), d.mets)
    add("D1 참고: 중간값 BMI", d.gate * d.bmi_mid.between(18.5, 25, inclusive="left"), d.mets)
    add("위험군 완화: 5요소 중 2개 이상", d.w_disc, d.mets2)
    add("D5 보조: 비허리 대사이상(4요소 중 2개)", d.w_disc, d.nonwaist)
    add("남성만 (2018~23 비교 기준)", d.w_disc[d.sex == 1], d.mets[d.sex == 1])
    add("여성만", d.w_disc[d.sex == 2], d.mets[d.sex == 2])
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "H1_sensitivity_2017.csv", index=False, encoding="utf-8-sig")
    print(t.to_string())
    return t


def h1_d4(df):
    """D4 숨은 흡연자 경계 분석 (2017, 여성 + 전체)."""
    d = df[df.year == 2017]
    f = d[d.sex == 2]
    s_obs = (f.smk == 3).mean()
    M_all, DM_all, D_all = d.mets.sum(), (d.w_disc * d.mets).sum(), d.w_disc.sum()
    M_f, DM_f, D_f = f.mets.sum(), (f.w_disc * f.mets).sum(), f.w_disc.sum()
    rows = [{"시나리오": "관찰(보정 없음)", "k": 1, "숨은흡연자 수": 0,
             "여성 주지표%": pct(DM_f / M_f), "전체 주지표%": pct(DM_all / M_all), "여성 할인대상중위험군%": pct(DM_f / D_f)}]
    for k in [1.6, 2.6]:
        x = s_obs * (k - 1) * len(f)
        x1 = min(x, DM_f)  # 극단 ① 전부 할인∩위험군에서 제외
        x2 = min(x, D_f - DM_f)  # 극단 ② 전부 할인∩비위험군에서 제외
        rows.append({"시나리오": f"k={k} 극단① 할인∩위험군", "k": k, "숨은흡연자 수": round(x),
                     "여성 주지표%": pct((DM_f - x1) / M_f), "전체 주지표%": pct((DM_all - x1) / M_all),
                     "여성 할인대상중위험군%": pct((DM_f - x1) / (D_f - x1))})
        rows.append({"시나리오": f"k={k} 극단② 할인∩비위험군", "k": k, "숨은흡연자 수": round(x),
                     "여성 주지표%": pct(DM_f / M_f), "전체 주지표%": pct(DM_all / M_all),
                     "여성 할인대상중위험군%": pct(DM_f / (D_f - x2))})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "D4_hidden_smoker_bounds_2017.csv", index=False, encoding="utf-8-sig")
    print(f"  D4 여성 관찰 현재흡연 {pct(s_obs, 2)}%\n", t.to_string())
    return t


def h1_men_2018_2023(df):
    """남성 2018~23 연장 (지질 측정자만, 내림 코딩)."""
    rows = []
    d17 = df[(df.year == 2017) & (df.sex == 1)]
    m = d17[d17.mets == 1]
    rows.append({"year": 2017, "대상": "남성 전체(지질 전원 측정)", "주지표%": pct(m.w_disc.mean(), 2), "위험군 수": len(m)})
    for y in range(2018, 2024):
        if y == 2019:  # 원자료 흡연 코드가 1·2뿐(3 없음): 남성 65%가 2 → 과거+현재흡연이 합쳐진 코딩, 현재흡연 식별 불가
            rows.append({"year": y, "대상": "제외: 흡연 코드 1·2만 존재(현재흡연 식별 불가)", "주지표%": np.nan, "위험군 수": np.nan})
            continue
        x = load_year(y, ["sex", "age_code", "height", "weight", "waist", "sbp", "dbp", "fbg", "tg", "hdl", "smk"])
        x = x[x.sex == 1].copy()
        for c in ["waist", "sbp", "dbp", "fbg", "tg", "hdl", "height", "weight", "smk"]:
            x[c] = pd.to_numeric(x[c], errors="coerce")
        x.loc[~x.waist.between(40, 200), "waist"] = np.nan
        x = x.dropna(subset=["waist", "sbp", "dbp", "fbg", "tg", "hdl", "height", "weight", "smk"])
        n = ((x.waist >= 90).astype(int) + ((x.sbp >= 130) | (x.dbp >= 85)).astype(int) + (x.fbg >= 100).astype(int)
             + (x.tg >= 150).astype(int) + (x.hdl < 40).astype(int))
        gate = ((x.smk != 3) & (x.sbp <= 139) & (x.dbp <= 89)).astype(float)
        w = gate * bmi_prob(x.height, x.weight, pd.Series(y, index=x.index), 18.5, 25.0)
        r = w[n >= 3]
        rows.append({"year": y, "대상": "남성 지질 측정자", "주지표%": pct(r.mean(), 2), "위험군 수": len(r)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "H1_men_2017_2023.csv", index=False, encoding="utf-8-sig")
    print(t.to_string())
    return t


# ======================= H2 =======================
def h2(df, outcome="mets", tag=""):
    d = df[df.year == 2017]
    w = d.w_disc

    def rate(g):
        return (g.w_disc * g[outcome]).sum() / g.w_disc.sum()

    std = d.groupby("age_code").w_disc.sum()  # 2017 할인 대상 전체의 5세 연령 분포
    r_age = d.groupby(["sex", "age_code"]).apply(rate).unstack(0)
    std_m = (r_age[1] * std).sum() / std.sum()
    std_f = (r_age[2] * std).sum() / std.sum()
    ha = cohen_h(std_m, std_f)
    rows = [{"비교": "ⓐ 남 vs 여 (연령 직접표준화)", "비율1%": pct(std_m, 2), "비율2%": pct(std_f, 2), "Cohen h": round(ha, 3)}]
    hs = [abs(ha)]
    for sx, lab in [(1, "남"), (2, "여")]:
        y_ = rate(d[(d.sex == sx) & d.age_code.between(5, 8)])
        o_ = rate(d[(d.sex == sx) & (d.age_code >= 13)])
        hb = cohen_h(y_, o_)
        hs.append(abs(hb))
        rows.append({"비교": f"ⓑ {lab} 20~39세 vs 60세+", "비율1%": pct(y_, 2), "비율2%": pct(o_, 2), "Cohen h": round(hb, 3)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"H2_comparisons{tag}.csv", index=False, encoding="utf-8-sig")
    # 기술: 성×10세 셀, 시도 (성·연령 직접표준화)
    d = d.assign(age10=((d.age_code - 5) // 2 * 10 + 20).clip(upper=80))
    cell = d.groupby(["sex", "age10"]).apply(lambda g: pct(rate(g), 1)).unstack(0).rename(columns={1: "남", 2: "여"})
    cell.to_csv(OUT / f"H2_cells_sex_age{tag}.csv", encoding="utf-8-sig")
    stdsa = d.groupby(["sex", "age10"]).w_disc.sum()
    sido = d.groupby("sido").apply(lambda g: pct((g.groupby(["sex", "age10"]).apply(rate).reindex(stdsa.index) * stdsa).sum() / stdsa.sum(), 2))
    sido.rename("성·연령표준화 할인대상중위험군%").to_csv(OUT / f"H2_sido_std{tag}.csv", encoding="utf-8-sig")
    if not tag:
        judge("H2", "max |Cohen h| (남녀 표준화, 성별 20~39 vs 60+)", round(max(hs), 3), t[["비교", "Cohen h"]].to_dict("records"),
              "|h| ≥ 0.2 하나라도", "지지" if max(hs) >= 0.2 else "기각")
    print(t.to_string())
    return t, cell


# ======================= H3 =======================
def std_trend(df, outcome, weight=None, years=YEARS):
    """20~39세, 2017 20~39세 성×5세 구성으로 직접표준화한 연도별 비율과 OLS 기울기."""
    d = df[df.age_code.between(5, 8) & df.year.isin(years)]
    std = df[(df.year == 2017) & df.age_code.between(5, 8)].groupby(["sex", "age_code"]).size()
    if weight is None:
        r = d.groupby(["year", "sex", "age_code"])[outcome].mean()
    else:
        r = d.assign(_n=d[weight] * d[outcome]).groupby(["year", "sex", "age_code"])[["_n", weight]].sum()
        r = r._n / r[weight]
    r = r.unstack(["sex", "age_code"])[std.index]
    s = (r * std).sum(axis=1) / std.sum()
    lr = stats.linregress(s.index, s.values * 100)
    t = stats.t.ppf(0.975, len(s) - 2)
    return s, lr.slope, lr.slope - t * lr.stderr, lr.slope + t * lr.stderr


def h3(df):
    out = {}
    s, b, lo, hi = std_trend(df, "mets")
    out["주: 20~39세 대사증후군(3개+)"] = (s, b, lo, hi)
    v = "지지" if b >= 0.4 else ("부분 지지" if b > 0 and lo > 0 else "기각")
    judge("H3", "20~39세 위험군 연간 변화(%p/년, 표준화)", round(b, 3), f"[{lo:.3f}, {hi:.3f}]",
          "≥0.4 지지 / 0~0.4(CI하한>0) 부분 / 그 외 기각", v)
    out["D3: 혈압 뺀 4요소 중 2개+"] = std_trend(df, "nonbp")
    out["위험군 완화: 5요소 중 2개+"] = std_trend(df, "mets2")
    for c, lab in [("c_waist", "요소: 복부비만"), ("c_bp", "요소: 혈압"), ("c_glucose", "요소: 공복혈당"),
                   ("c_tg", "요소: 중성지방"), ("c_hdl", "요소: 저HDL")]:
        out[lab] = std_trend(df, c)
    out["보조: 할인 대상 중 위험군"] = std_trend(df, "mets", weight="w_disc")
    out["D2: 할인 대상 중 위험군 (2014·15 제외)"] = std_trend(df, "mets", weight="w_disc",
                                                     years=[y for y in YEARS if y not in (2014, 2015)])
    out["D5: 비허리 대사이상"] = std_trend(df, "nonwaist")
    rows = []
    for k, (s, b, lo, hi) in out.items():
        rows.append({"분석": k, **{y: pct(v, 2) for y, v in s.items()}, "기울기 %p/년": round(b, 3),
                     "CI": f"{lo:.3f}~{hi:.3f}", "판정 규칙 적용": "지지" if b >= 0.4 else ("부분 지지" if b > 0 and lo > 0 else "기각")})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "H3_trends.csv", index=False, encoding="utf-8-sig")
    print(t[["분석", "기울기 %p/년", "CI", "판정 규칙 적용"]].to_string())
    return out


# ======================= H4 =======================
def h4(df, B=200, seed=20261203):
    d = df[df.year == 2017].dropna(subset=["bmi_mid", "waist", "whtr_mid"])
    rng = np.random.default_rng(seed)
    rows, boots, verdicts = [], [], {}
    for sx, lab in [(1, "남"), (2, "여")]:
        g = d[d.sex == sx]
        y = g.nonwaist.to_numpy()
        X = {"BMI": g.bmi_mid.to_numpy(), "허리둘레": g.waist.to_numpy(), "WHtR": g.whtr_mid.to_numpy()}
        auc = {k: roc_auc_score(y, v) for k, v in X.items()}
        bs = {k: [] for k in X}
        for _ in range(B):
            i = rng.integers(0, len(y), len(y))
            for k, v in X.items():
                bs[k].append(roc_auc_score(y[i], v[i]))
        bs = {k: np.array(v) for k, v in bs.items()}
        for k in ["허리둘레", "WHtR"]:
            diff = bs[k] - bs["BMI"]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            dd = auc[k] - auc["BMI"]
            v = "지지" if dd >= 0.03 else ("부분 지지" if dd > 0 and lo > 0 else "기각")
            verdicts[(k, lab)] = v
            rows.append({"성별": lab, "지표": k, "AUC": round(auc[k], 4), "BMI AUC": round(auc["BMI"], 4),
                         "차이": round(dd, 4), "부트스트랩 95% CI": f"{lo:.4f}~{hi:.4f}", "판정": v,
                         "AUC 수준(H&L)": "우수" if auc[k] >= .8 else ("수용 가능" if auc[k] >= .7 else "미흡(<0.7)")})
        rows.append({"성별": lab, "지표": "BMI", "AUC": round(auc["BMI"], 4), "AUC 수준(H&L)":
                     "우수" if auc["BMI"] >= .8 else ("수용 가능" if auc["BMI"] >= .7 else "미흡(<0.7)")})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "H4_auc_2017.csv", index=False, encoding="utf-8-sig")
    print(t.to_string())
    full = [k for k in ["허리둘레", "WHtR"] if verdicts[(k, "남")] == "지지" and verdicts[(k, "여")] == "지지"]
    anyp = any(v in ("지지", "부분 지지") for v in verdicts.values())
    judge("H4", "허리 지표 AUC − BMI AUC (2017, 성별)", {f"{k}-{s}": v for (k, s), v in verdicts.items()}, "부트스트랩 200회",
          "같은 허리 지표가 남녀 모두 ≥0.03 → 지지", "지지" if full else ("부분 지지" if anyp else "기각"))
    return t


def h4_practical(df, seed=20261203):
    """같은 인원에게 할인할 때 위험군 비율 + WHtR<0.5 규칙 (2017, 성별)."""
    d = df[(df.year == 2017) & (df.gate == 1)].dropna(subset=["bmi_mid", "waist", "whtr_mid"])
    d = d.sample(frac=1, random_state=seed)  # 동점 처리용 무작위 순서
    allm = df[df.year == 2017]
    rows = []
    for sx, lab in [(1, "남"), (2, "여")]:
        g = d[d.sex == sx]
        sel_bmi = g.bmi_mid.between(18.5, 25, inclusive="left")
        N = int(sel_bmi.sum())
        M = allm[(allm.sex == sx)].mets.sum()
        for name, sel in [("BMI 18.5~25 (현행)", sel_bmi),
                          ("허리둘레 낮은 순 N명", g.waist.rank(method="first") <= N),
                          ("WHtR 낮은 순 N명", g.whtr_mid.rank(method="first") <= N),
                          ("WHtR < 0.5 규칙", g.whtr_mid < 0.5)]:
            s = g[sel]
            rows.append({"성별": lab, "규칙": name, "할인 인원": len(s), "할인대상중위험군%": pct(s.mets.mean(), 2),
                         "할인대상중비허리대사이상%": pct(s.nonwaist.mean(), 2),
                         "놓친 위험군%(위험군 중 할인)": pct(s.mets.sum() / M, 2)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "H4_practical_2017.csv", index=False, encoding="utf-8-sig")
    print(t.to_string())
    return t


def figures(t1, h3out, t4):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.fill_between(t1.index, t1.CI하한, t1.CI상한, color=C1, alpha=.2, lw=0)
    ax.plot(t1.index, t1["주지표_위험군중할인대상%"], color=C1, marker="o", ms=4)
    ax.axhline(30, color="#333", ls=":", lw=1)
    ax.text(2009, 30.3, "판정 기준 30% (민감도 70%)", fontsize=8)
    ax.set_title("H1 위험군 중 할인 대상 비율 (%, 95% CI)", loc="left", fontsize=11)
    ax.set_xticks(YEARS)
    fig.tight_layout(); fig.savefig(FIG / "H1_trend.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, col in [("주: 20~39세 대사증후군(3개+)", C1), ("D3: 혈압 뺀 4요소 중 2개+", C2), ("D5: 비허리 대사이상", C3)]:
        s, b, lo, hi = h3out[k]
        ax.plot(s.index, s.values * 100, color=col, marker="o", ms=4, label=f"{k} ({b:+.2f}%p/년)")
    ax.set_title("H3 20~39세 비율 추이 (2017 구성 표준화, %)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8); ax.set_xticks(YEARS)
    fig.tight_layout(); fig.savefig(FIG / "H3_trend.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    t = t4.dropna(subset=["AUC"])
    lab = t.성별 + " " + t.지표
    cols = [GRAY if x == "BMI" else (C1 if x == "허리둘레" else C3) for x in t.지표]
    ax.barh(lab, t.AUC, color=cols, height=.6)
    for i, v in enumerate(t.AUC):
        ax.text(v + .002, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(.5, max(t.AUC) + .05)
    ax.set_title("H4 비허리 대사이상 판별 AUC (2017)", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "H4_auc.png"); plt.close(fig)


def main():
    df = load()
    print("\n=== H1 ==="); t1 = h1(df)
    print("\n--- H1 민감도 ---"); h1_sensitivity(df)
    print("\n--- D4 ---"); h1_d4(df)
    print("\n--- 남성 2018~23 ---"); h1_men_2018_2023(df)
    print("\n=== H2 ==="); h2(df)
    print("\n--- H2 D5 보조(비허리) ---"); h2(df, "nonwaist", "_D5_nonwaist")
    print("\n=== H3 ==="); h3o = h3(df)
    print("\n=== H4 ==="); t4 = h4(df)
    print("\n--- H4 실무 번역 ---"); h4_practical(df)
    figures(t1, h3o, t4)
    pd.DataFrame(RESULTS).to_csv(OUT / "00_verdicts.csv", index=False, encoding="utf-8-sig")
    print("\n완료 →", OUT)


if __name__ == "__main__":
    main()
