"""2009~2017년 건강검진정보를 하나의 분석용 테이블로 만든다.

1. 컬럼명 표준화 (common.COLUMN_KEYWORDS)
2. 코드 통일: 연령대코드(2014 체계), 제주 50->49, 음주 Y/N -> 1/0
3. 이상값 정리: 입력 오류로 볼 수밖에 없는 값만 결측 처리 (규칙과 건수를 로그로 남김)
4. 파생 변수: BMI·BMI 분류, 허리-키 비율, TG/HDL 비율, 대사증후군 5요소와 위험군 여부
출력: data/processed/health_2009_2017.parquet, reports/preprocess_log.csv
"""
import numpy as np
import pandas as pd
from common import AGE_LABELS, PROCESSED, REPORTS, load_year, unify_age_code, bmi_mid, bin_lower

YEARS = list(range(2009, 2018))
KEEP = ["year", "sex", "age_code", "sido", "height", "weight", "waist", "sbp", "dbp",
        "fbg", "tc", "tg", "hdl", "ldl", "ast", "alt", "ggt", "smk", "drk"]

# 측정·입력 오류로 보는 범위 밖 값 (넓게 잡아 실제 극단값은 남긴다)
PLAUSIBLE = {
    "waist": (40, 200),   # 999는 결측 코드
    "sbp": (60, 300),
    "dbp": (30, 200),
    "fbg": (30, 1000),
    "tg": (10, 5000),
    "hdl": (5, 200),
    "tc": (50, 1000),
}


def clean(df: pd.DataFrame, year: int, log: list) -> pd.DataFrame:
    def drop(var, mask, rule):
        n = int(mask.sum())
        log.append({"year": year, "변수": var, "규칙": rule, "결측처리_건수": n})
        df.loc[mask, var] = np.nan

    for var, (lo, hi) in PLAUSIBLE.items():
        drop(var, df[var].notna() & ~df[var].between(lo, hi), f"{lo}~{hi} 밖")
    # 논리적으로 불가능한 조합
    bad_bp = df.sbp.notna() & df.dbp.notna() & (df.dbp >= df.sbp)
    drop("sbp", bad_bp, "이완기 >= 수축기")
    df.loc[bad_bp, "dbp"] = np.nan
    drop("hdl", df.hdl.notna() & df.tc.notna() & (df.hdl >= df.tc), "HDL >= 총콜레스테롤")
    return df


def derive(df: pd.DataFrame) -> pd.DataFrame:
    df["bmi"] = df.weight / (df.height / 100) ** 2  # 5cm·5kg 단위라 근사값
    # 대한비만학회 기준 (한국인)
    df["bmi_cat"] = pd.cut(df.bmi, [0, 18.5, 23, 25, np.inf], right=False,
                           labels=["저체중", "정상", "비만전단계", "비만"])
    df["whtr"] = df.waist / df.height
    # D1 (2026-12-03): 구간 중간값 BMI·WHtR, 2014·15 올림 코딩 반영. 위 bmi·whtr(하한값)는 민감도 분석용으로 유지
    df["bmi_mid"] = bmi_mid(df.height, df.weight, df.year)
    df["whtr_mid"] = df.waist / (bin_lower(df.height, df.year) + 2.5)
    df["tg_hdl"] = df.tg / df.hdl

    # 대사증후군 5요소 (NCEP-ATP III 변형, 복부비만은 대한비만학회 한국인 기준)
    # 공개 데이터에 복약 정보가 없어 수치만으로 판정한다.
    male = df.sex == 1
    comp = {
        "c_waist": np.where(male, df.waist >= 90, df.waist >= 85),
        "c_bp": (df.sbp >= 130) | (df.dbp >= 85),
        "c_glucose": df.fbg >= 100,
        "c_tg": df.tg >= 150,
        "c_hdl": np.where(male, df.hdl < 40, df.hdl < 50),
    }
    src = {"c_waist": ["waist"], "c_bp": ["sbp", "dbp"], "c_glucose": ["fbg"],
           "c_tg": ["tg"], "c_hdl": ["hdl"]}
    for c, val in comp.items():
        s = pd.Series(val, index=df.index).astype("boolean")
        s[df[src[c]].isna().any(axis=1)] = pd.NA
        df[c] = s
    cs = list(comp)
    df["mets_n"] = df[cs].sum(axis=1, skipna=False).astype("Int8")
    df["mets"] = (df.mets_n >= 3).astype("boolean")
    df.loc[df.mets_n.isna(), "mets"] = pd.NA
    return df


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    log, parts = [], []
    for y in YEARS:
        d = load_year(y, KEEP)
        d["year"] = y
        d["age_code"] = unify_age_code(d.age_code, y)
        d["sido"] = d.sido.replace({50: 49})  # 2017년 제주 코드 변경
        d["drk"] = d.drk.map({"Y": 1, "N": 0})  # 2016은 원자료에 음주 값 없음
        d = clean(d, y, log)
        parts.append(d)
        print(f"{y}: {len(d):,}행")

    df = derive(pd.concat(parts, ignore_index=True))
    df["age_group"] = pd.Categorical(df.age_code.map(AGE_LABELS), categories=list(AGE_LABELS.values()), ordered=True)
    for c in ["year", "sex", "age_code", "sido"]:
        df[c] = df[c].astype("int16")
    for c in ["smk", "drk"]:
        df[c] = df[c].astype("Int8")
    df = df[["year", "sex", "age_code", "age_group", "sido", *KEEP[4:],
             "bmi", "bmi_cat", "whtr", "bmi_mid", "whtr_mid", "tg_hdl",
             "c_waist", "c_bp", "c_glucose", "c_tg", "c_hdl", "mets_n", "mets"]]

    out = PROCESSED / "health_2009_2017.parquet"
    df.to_parquet(out, index=False)
    log = pd.DataFrame(log)
    log.to_csv(REPORTS / "preprocess_log.csv", index=False, encoding="utf-8-sig")

    print(f"\n저장: {out} ({len(df):,}행 × {df.shape[1]}열)")
    print("\n이상값 결측 처리 (8개 연도 합계):")
    print(log.groupby(["변수", "규칙"]).결측처리_건수.sum().to_string())
    print(f"\n대사증후군 판정 가능: {df.mets.notna().mean():.2%}")
    print("\n연도별 대사증후군 위험군 비율:")
    print(df.groupby("year").mets.mean().round(3).to_string())
    print("\nBMI 정상인데 위험군 (연도별):")
    print(df[df.bmi_cat == "정상"].groupby("year").mets.mean().round(3).to_string())


if __name__ == "__main__":
    main()
