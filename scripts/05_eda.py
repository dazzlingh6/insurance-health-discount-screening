"""탐색적 분석(EDA) — 가설 판정 지표는 계산하지 않는다.

원칙 (docs/EDA_작업로그.md 0절): 사각지대 비율(할인 대상 × 위험군), 위험군(mets) 추이, AUC는
확증 분석 전까지 보지 않는다. 여기서는 데이터 품질·분포·측정 방식·표본 구성만 본다.

E1 개요: 연도별 변수 분포·결측·이상값
E2 신장·체중 코딩: 2014~2015 분포 이동 → 연도별 코딩(내림/올림) 판정, 공식 통계(대한비만학회 2024)와 대조
E3 BMI 경계 불확실성: 5cm·5kg 구간 때문에 할인 BMI 기준(18.5~25) 판정이 흔들리는 비율
E4 혈압 끝자리 쏠림: 130/85(위험 요소), 139/89(할인 기준) 경계값 주변
E5 흡연 자기보고: 성·연령·연도별 분포, 외부 문헌과 대조
E6 20~39세 여성: BMI 구간별 허리둘레 분포와 개별 요소 해당률 (위험군·할인 대상은 계산하지 않음)
E7 표본 구성 변화: 성·연령 구성, 구성 변화가 단순 평균 추이에 주는 영향
출력: reports/eda/*.csv, reports/eda/fig/*.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import PROCESSED, REPORTS

OUT = REPORTS / "eda"
FIG = OUT / "fig"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "figure.dpi": 130})
C1, C2, C3, GRAY = "#257de0", "#f47230", "#00b894", "#999999"  # dataviz 기본 팔레트 slot 1~3

YEARS = list(range(2009, 2018))
CEIL_YEARS = {2014, 2015}  # E2에서 판정: 이 두 해만 신장·체중을 올림으로 기록
AGE10 = {5: "20대", 6: "20대", 7: "30대", 8: "30대", 9: "40대", 10: "40대", 11: "50대", 12: "50대",
         13: "60대", 14: "60대", 15: "70대", 16: "70대", 17: "80+", 18: "80+"}
AGE10_ORDER = ["20대", "30대", "40대", "50대", "60대", "70대", "80+"]

# 대한비만학회 비만병 팩트시트 2024 (docs/references/literature/10_…pdf) — 국민건강보험 일반건강검진 수검자 전체,
# 실측 신장·체중. 연도별 값은 2010 인구로 성·연령 표준화된 값(p.10, p.11), 연령별 값은 2013년(p.14, p.15).
# PDF 그래프 라벨에서 읽은 값 — 순서는 페이지 이미지로 확인 필요 (작업로그 '사용자 확인' 항목)
KOSSO_OBESITY = {"남": [37.9, 38.8, 40.7, 42.0, 43.8], "여": [23.7, 23.7, 24.5, 25.0, 25.9]}  # 2013~2017
KOSSO_ABD = {"남": [22.4, 22.9, 24.7, 25.7, 26.9], "여": [16.4, 16.5, 17.3, 17.7, 18.0]}
KOSSO_OBESITY_2013_AGE = {
    "남": [32.2, 42.3, 41.9, 38.8, 36.0, 29.7, 20.6],
    "여": [10.3, 15.4, 22.8, 29.8, 38.6, 39.1, 27.5],
}


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", encoding="utf-8-sig")
    return df


def bmi_variants(df):
    """BMI 세 가지: 전처리 그대로(구간 하한), 전 연도 내림 가정 중간값, 연도별 코딩 반영 중간값."""
    ceil = df.year.isin(CEIL_YEARS)
    shift = np.where(ceil, -2.5, 2.5)
    return pd.DataFrame({
        "하한값(현행)": df.weight / (df.height / 100) ** 2,
        "중간값(내림 가정)": (df.weight + 2.5) / ((df.height + 2.5) / 100) ** 2,
        "중간값(연도별 코딩)": (df.weight + shift) / ((df.height + shift) / 100) ** 2,
    }, index=df.index)


def cell_prob(hlo, wlo, lo=25.0, hi=np.inf):
    """신장 [hlo, hlo+5)·체중 [wlo, wlo+5) 칸 안에서 실제값이 고르게 분포한다고 가정할 때 lo ≤ BMI < hi 확률."""
    g = np.linspace(0.05, 4.95, 50)
    key = pd.DataFrame({"h": hlo, "w": wlo})
    uniq = key.drop_duplicates().dropna()
    prob = {}
    for h, w in uniq.itertuples(index=False):
        H, W = np.meshgrid((h + g) / 100, w + g)
        b = W / H ** 2
        prob[(h, w)] = ((b >= lo) & (b < hi)).mean()
    return pd.Series([prob.get(k, np.nan) for k in zip(key.h, key.w)], index=key.index)


def std_rate(df, flag, std_weights):
    """성별 안에서 10세 연령 구성을 표준 구성으로 맞춘 직접표준화 비율."""
    r = df.groupby(["year", "age10"], observed=True)[flag].mean().unstack()
    return (r[std_weights.index] * std_weights).sum(axis=1) / std_weights.sum()


def main():
    cols = ["year", "sex", "age_code", "sido", "height", "weight", "waist", "sbp", "dbp", "fbg",
            "tc", "tg", "hdl", "ldl", "ast", "alt", "ggt", "smk", "drk", "c_waist", "c_bp",
            "c_glucose", "c_tg", "c_hdl"]
    df = pd.read_parquet(PROCESSED / "health_2009_2017.parquet", columns=cols)
    df["age10"] = df.age_code.map(AGE10)
    df["성별"] = df.sex.map({1: "남", 2: "여"})
    print(f"로드 {len(df):,}행")

    # ---------------- E1 개요 ----------------
    num = ["height", "weight", "waist", "sbp", "dbp", "fbg", "tc", "tg", "hdl", "ldl", "ast", "alt", "ggt"]
    desc = df.groupby("year")[num].describe(percentiles=[.01, .5, .99])
    desc = desc.loc[:, desc.columns.get_level_values(1).isin(["mean", "1%", "50%", "99%", "max"])]
    save(desc.round(1).T, "E1_yearly_summary")
    save(df[num + ["smk", "drk"]].isna().groupby(df.year).mean().round(4).T, "E1_missing_rate")
    save(pd.DataFrame({"LDL>1000": (df.ldl > 1000).groupby(df.year).sum(),
                       "LDL>TC": (df.ldl > df.tc).groupby(df.year).sum()}), "E1_ldl_outliers")
    print("E1 완료")

    # ---------------- E2 신장·체중 코딩 ----------------
    hw = df.groupby(["year", "성별"])[["height", "weight", "waist"]].mean().round(2).unstack()
    save(hw, "E2_mean_height_weight_waist")
    # 2013 분포에 올림을 적용했을 때 2014 분포를 재현하는지: 정확히 5의 배수인 비율 p를 모르므로 p를 0~1로 바꿔
    # 가장 잘 맞는 p와 그때의 오차를 본다 (남성 신장)
    m13 = df[(df.year == 2013) & (df.sex == 1)].height.value_counts(normalize=True).sort_index()
    m14 = df[(df.year == 2014) & (df.sex == 1)].height.value_counts(normalize=True).sort_index()
    fits = []
    for p in np.arange(0, 1.01, 0.05):
        pred = (m13.shift(1, fill_value=0) * (1 - p) + m13 * p)  # (1-p)는 한 칸 위로, p는 그대로
        pred.index = m13.index
        e = (pred.reindex(m14.index, fill_value=0) - m14).abs().sum() / 2
        fits.append({"p_정확히_5의배수": round(p, 2), "총변동거리": round(e, 4)})
    fits = pd.DataFrame(fits)
    e_floor = (m13.reindex(m14.index, fill_value=0) - m14).abs().sum() / 2
    fits.loc[len(fits)] = {"p_정확히_5의배수": "코딩 동일 가정(이동 없음)", "총변동거리": round(e_floor, 4)}
    save(fits, "E2_ceiling_fit_male_height_2013to2014")

    # 공식 통계 대조: 비만병(BMI≥25) — BMI 세 정의 / 복부비만(허리둘레, 구간화 안 됨)은 대조군
    bmis = bmi_variants(df)
    std_w = df[df.year == 2013].groupby("age10").size().reindex(AGE10_ORDER)  # 2013 표본 연령 구성
    rows = []
    for sx in ["남", "여"]:
        s = df.sex == (1 if sx == "남" else 2)
        sub = df.loc[s, ["year", "age10", "c_waist"]].copy()
        sub["c_waist"] = sub.c_waist.astype(float)
        for name in bmis:
            sub[name] = (bmis.loc[s, name] >= 25).astype(float)
        lo_shift = np.where(df.loc[s, "year"].isin(CEIL_YEARS), -5, 0)
        sub["확률(구간 내 균등)"] = cell_prob(df.loc[s, "height"] + lo_shift, df.loc[s, "weight"] + lo_shift)
        sw = df[s & (df.year == 2013)].groupby("age10").size().reindex(AGE10_ORDER)
        for name in list(bmis) + ["확률(구간 내 균등)", "c_waist"]:
            r = std_rate(sub, name, sw) * 100
            for y, v in r.items():
                rows.append({"성별": sx, "지표": "복부비만" if name == "c_waist" else f"비만(BMI≥25) {name}",
                             "year": y, "표본(2013구성 표준화)": round(v, 2)})
    e2 = pd.DataFrame(rows)
    kos = []
    for sx in ["남", "여"]:
        for i, y in enumerate(range(2013, 2018)):
            kos.append({"성별": sx, "year": y, "KOSSO_비만": KOSSO_OBESITY[sx][i], "KOSSO_복부비만": KOSSO_ABD[sx][i]})
    save(e2.pivot_table(index=["성별", "year"], columns="지표", values="표본(2013구성 표준화)")
         .join(pd.DataFrame(kos).set_index(["성별", "year"])), "E2_obesity_vs_KOSSO_by_year")

    # 2013 연령별 비만병 유병률 비교 (2013은 내림 코딩 연도 → 하한값 vs 중간값 판정)
    a = []
    d13 = df.year == 2013
    for sx in ["남", "여"]:
        s = d13 & (df.sex == (1 if sx == "남" else 2))
        flags = {"하한값(현행)": bmis.loc[s, "하한값(현행)"] >= 25,
                 "중간값(내림 가정)": bmis.loc[s, "중간값(내림 가정)"] >= 25,
                 "확률(구간 내 균등)": cell_prob(df.loc[s, "height"], df.loc[s, "weight"])}
        for name, f in flags.items():
            r = f.groupby(df.loc[s, "age10"]).mean().reindex(AGE10_ORDER) * 100
            for ag, v in r.items():
                a.append({"성별": sx, "연령": ag, "정의": name, "표본": round(v, 1)})
    a = pd.DataFrame(a).pivot_table(index=["성별", "연령"], columns="정의", values="표본")
    a["KOSSO_2013"] = [v for sx in ["남", "여"] for v in KOSSO_OBESITY_2013_AGE[sx]]
    a = a.reindex([(sx, ag) for sx in ["남", "여"] for ag in AGE10_ORDER])
    for name in ["하한값(현행)", "중간값(내림 가정)", "확률(구간 내 균등)"]:
        a[f"오차_{name}"] = (a[name] - a.KOSSO_2013).round(1)
    save(a, "E2_obesity_2013_by_age_vs_KOSSO")
    print("E2 완료")

    # 그림: 연도별 비만병 유병률 — KOSSO vs 표본 정의별 (성별 소패널)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, sx in zip(axes, ["남", "여"]):
        sub = e2[e2.성별 == sx]
        for name, col, ls in [("하한값(현행)", GRAY, "--"), ("중간값(연도별 코딩)", C3, "-"), ("확률(구간 내 균등)", C1, "-")]:
            t = sub[sub.지표 == f"비만(BMI≥25) {name}"]
            ax.plot(t.year, t["표본(2013구성 표준화)"], ls, color=col, marker="o", ms=4, label=f"표본: {name}")
        ax.plot(range(2013, 2018), KOSSO_OBESITY[sx], color=C2, marker="s", ms=5, label="대한비만학회 2024 (전수, 표준화)")
        ax.axvspan(2013.5, 2015.5, color="#f2f2f2", zorder=0)
        ax.set_title(f"{sx}성 비만병(BMI≥25) 유병률 (%)", loc="left", fontsize=11)
        ax.set_xticks(YEARS)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].text(2014.5, axes[1].get_ylim()[1], "2014~15\n올림 코딩", ha="center", va="top", fontsize=8, color="#666")
    fig.tight_layout()
    fig.savefig(FIG / "E2_obesity_trend_vs_KOSSO.png")
    plt.close(fig)

    # ---------------- E3 BMI 경계 불확실성 ----------------
    # 연도별 코딩 반영: 내림 연도 실제값 ∈ [v, v+5), 올림 연도 ∈ (v-5, v]
    lo_shift = np.where(df.year.isin(CEIL_YEARS), -5, 0)
    hlo, wlo = df.height + lo_shift, df.weight + lo_shift
    cells = pd.DataFrame({"year": df.year, "sex": df.sex, "hlo": hlo, "wlo": wlo})
    # 각 (신장, 체중) 구간 안에서 실제값이 고르게 분포한다고 가정하고, 18.5≤BMI<25(할인 BMI 조건)일 확률을 계산
    g = np.linspace(0.05, 4.95, 50)
    uniq = cells[["hlo", "wlo"]].drop_duplicates().dropna()
    probs = {}
    for h, w in uniq.itertuples(index=False):
        H, W = np.meshgrid((h + g) / 100, w + g)
        b = W / H ** 2
        probs[(h, w)] = ((b >= 18.5) & (b < 25)).mean()
    cells["p_in"] = [probs.get((h, w), np.nan) for h, w in zip(cells.hlo, cells.wlo)]
    mid = (cells.wlo + 2.5) / ((cells.hlo + 2.5) / 100) ** 2
    cells["mid_in"] = (mid >= 18.5) & (mid < 25)
    cells["애매"] = cells.p_in.between(0.001, 0.999)  # 같은 칸 안에 기준 안·밖이 섞임
    cells["오분류확률"] = np.where(cells.mid_in, 1 - cells.p_in, cells.p_in)
    e3 = cells.groupby(["year", "sex"]).agg(판정_애매한_비율=("애매", "mean"), 기대_오분류율=("오분류확률", "mean"),
                                            중간값기준_할인BMI충족=("mid_in", "mean"))
    save((e3 * 100).round(2), "E3_bmi_boundary_uncertainty")
    # 대표 칸 예시
    ex = pd.DataFrame([{"신장구간": f"{h}~{h+4}", "체중구간": f"{w}~{w+4}",
                        "BMI최소": round(w / ((h + 5) / 100) ** 2, 1), "BMI최대": round((w + 5) / (h / 100) ** 2, 1),
                        "18.5~25일 확률(%)": round(probs[(h, w)] * 100, 1)}
                       for h, w in [(170, 70), (160, 60), (155, 55), (175, 75), (165, 50)] if (h, w) in probs])
    save(ex, "E3_bmi_cell_examples")
    print("E3 완료")

    # ---------------- E4 혈압 끝자리 쏠림 ----------------
    e4 = pd.DataFrame({
        "수축기_끝자리0": (df.sbp % 10 == 0).groupby(df.year).mean(),
        "이완기_끝자리0": (df.dbp % 10 == 0).groupby(df.year).mean(),
        "수축기=130": (df.sbp == 130).groupby(df.year).mean(),
        "수축기=140": (df.sbp == 140).groupby(df.year).mean(),
        "수축기 135~139": ((df.sbp >= 135) & (df.sbp <= 139)).groupby(df.year).mean(),
        "이완기=85": (df.dbp == 85).groupby(df.year).mean(),
        "이완기=90": (df.dbp == 90).groupby(df.year).mean(),
        # 허리둘레도 끝자리 0·5 쏠림 → 복부비만 경계(남 90, 여 85)에 정확히 걸린 사람
        "남_허리=90": (df.waist == 90)[df.sex == 1].groupby(df.year).mean(),
        "남_허리 89~89.9": df.waist.between(89, 89.99)[df.sex == 1].groupby(df.year).mean(),
        "여_허리=85": (df.waist == 85)[df.sex == 2].groupby(df.year).mean(),
        "여_허리 84~84.9": df.waist.between(84, 84.99)[df.sex == 2].groupby(df.year).mean(),
    })
    save((e4 * 100).round(2), "E4_bp_digit_preference")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, y, col in [(axes[0], 2009, C2), (axes[1], 2017, C1)]:
        v = df.loc[(df.year == y) & df.sbp.between(110, 150), "sbp"].value_counts().sort_index()
        ax.bar(v.index, v.values / 1000, width=0.8, color=col)
        for t in (130, 139.5):
            ax.axvline(t, color="#333", lw=0.8, ls=":")
        ax.set_title(f"{y}년 수축기 혈압 분포 (천 명)", loc="left", fontsize=11)
        ax.text(130, ax.get_ylim()[1] * .95, " 130 위험요소", fontsize=8, color="#333")
        ax.text(139.5, ax.get_ylim()[1] * .85, " ≤139 할인", fontsize=8, color="#333")
    fig.tight_layout()
    fig.savefig(FIG / "E4_sbp_heaping_2009_vs_2017.png")
    plt.close(fig)
    print("E4 완료")

    # ---------------- E5 흡연 ----------------
    e5 = (df.dropna(subset=["smk"]).groupby(["성별", "year"]).smk.value_counts(normalize=True)
          .unstack().rename(columns={1: "비흡연", 2: "과거흡연", 3: "현재흡연"}) * 100).round(2)
    save(e5, "E5_smoking_by_sex_year")
    e5b = (df[df.year == 2017].dropna(subset=["smk"]).groupby(["성별", "age10"]).smk
           .apply(lambda s: (s == 3).mean() * 100).unstack().reindex(columns=AGE10_ORDER).round(2))
    save(e5b, "E5_current_smoking_2017_by_age")
    ext = pd.DataFrame([
        {"자료": "본 데이터 2009 (건강검진 문진, 자기보고)", "남_현재흡연": e5.loc[("남", 2009), "현재흡연"],
         "여_현재흡연": e5.loc[("여", 2009), "현재흡연"]},
        {"자료": "국민건강영양조사 2008 여성 자기보고 (Lee 2014, KJFM) [원문 확인]", "남_현재흡연": None, "여_현재흡연": 7.4},
        {"자료": "국민건강영양조사 2008 여성 코티닌>100ng/mL (Lee 2014) [원문 확인]", "남_현재흡연": None, "여_현재흡연": 11.8},
        {"자료": "국민건강영양조사 2008~11 자기보고 (Park 2014, BMC Womens Health 14:156) [원문 확인]", "남_현재흡연": 47.8, "여_현재흡연": 7.1},
        {"자료": "국민건강영양조사 2008~11 코티닌≥30ng/mL (Park 2014) [원문 확인]", "남_현재흡연": 55.1, "여_현재흡연": 18.2},
    ])
    save(ext, "E5_smoking_external_comparison")
    print("E5 완료")

    # ---------------- E6 20~39세 여성 ----------------
    yw = df[(df.sex == 2) & df.age_code.between(5, 8)].copy()
    yw["bmi"] = bmis.loc[yw.index, "중간값(연도별 코딩)"]
    yw["BMI구간"] = pd.cut(yw.bmi, [0, 18.5, 23, 25, 30, np.inf], right=False,
                         labels=["<18.5", "18.5~22.9", "23~24.9", "25~29.9", "30+"])
    comp = ["c_waist", "c_bp", "c_glucose", "c_tg", "c_hdl"]
    e6 = yw.groupby("BMI구간", observed=True).agg(
        인원=("waist", "size"), 허리_중앙값=("waist", "median"),
        허리_p90=("waist", lambda s: s.quantile(.9)),
        **{f"{c}_%": (c, lambda s: s.astype(float).mean() * 100) for c in comp})
    e6["인원비율_%"] = e6.인원 / e6.인원.sum() * 100
    save(e6.round(2), "E6_young_women_by_bmi_band_pooled")
    fig, ax = plt.subplots(figsize=(7, 4))
    for band, col in [("18.5~22.9", C1), ("23~24.9", C3), ("25~29.9", C2)]:
        w = yw.loc[yw.BMI구간 == band, "waist"].dropna()
        ax.hist(w, bins=np.arange(50, 111, 1), density=True, histtype="step", lw=2, color=col, label=f"BMI {band}")
    ax.axvline(85, color="#333", ls=":", lw=1)
    ax.text(85.5, ax.get_ylim()[1] * .9, "여성 복부비만 85cm", fontsize=8)
    ax.set_title("20~39세 여성, BMI 구간별 허리둘레 분포 (2009~2017 합산)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "E6_young_women_waist_by_bmi.png")
    plt.close(fig)
    print("E6 완료")

    # ---------------- E7 표본 구성 ----------------
    comp_t = (pd.crosstab([df.year], [df.성별, df.age10], normalize="index") * 100).round(2)
    save(comp_t, "E7_sex_age_composition")
    # 구성 변화의 영향: 허리둘레 평균(가설 지표 아님)의 단순 추이 vs 2017 구성 직접표준화 추이
    std = df[df.year == 2017].groupby(["sex", "age10"]).size()
    m = df.groupby(["year", "sex", "age10"]).waist.mean().unstack([1, 2])[std.index]
    e7 = pd.DataFrame({"허리_단순평균": df.groupby("year").waist.mean(),
                       "허리_2017구성표준화": (m * std).sum(axis=1) / std.sum()})
    e7["차이(단순-표준화)"] = e7.iloc[:, 0] - e7.iloc[:, 1]
    save(e7.round(2), "E7_composition_effect_waist")
    print("E7 완료 →", OUT)


if __name__ == "__main__":
    main()
