"""연도마다 다른 건강검진정보 CSV 컬럼명을 표준 이름으로 맞춰 읽는 공통 모듈."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

# 표준 이름 -> 원본 컬럼명에 들어 있는 키워드 (한글 연도 / 2009 영문)
COLUMN_KEYWORDS = {
    "year": ["기준년도", "HCHK_YEAR"],
    "sex": ["성별", "SEX"],
    "age_code": ["연령대", "AGE_GROUP"],
    "sido": ["시도", "SIDO"],
    "height": ["신장", "HEIGHT"],
    "weight": ["체중", "WEIGHT"],
    "waist": ["허리둘레", "WAIST"],
    "sbp": ["수축기", "BP_HIGH"],
    "dbp": ["이완기", "BP_LWST"],
    "fbg": ["식전혈당", "BLDS"],
    "tc": ["총콜레스테롤", "총 콜레스테롤", "TOT_CHOLE"],
    "tg": ["트리글리세라이드", "TRIGLYCERIDE"],
    "hdl": ["HDL"],
    "ldl": ["LDL"],
    "ast": ["AST"],
    "alt": ["ALT"],
    "ggt": ["감마", "GAMMA"],
    "smk": ["흡연", "SMK"],
    "drk": ["음주", "DRK"],
}

AVAILABLE_YEARS = list(range(2002, 2024))  # 2024는 포털에 파일 없음


def raw_path(year: int) -> Path:
    return RAW / f"건강검진정보_{year}.csv"


def encoding(year: int) -> str:
    return "utf-8-sig" if year == 2009 else "cp949"


def column_map(year: int) -> dict:
    """원본 컬럼명 -> 표준 이름. 해당 연도에 없는 변수는 빠진다."""
    cols = pd.read_csv(raw_path(year), encoding=encoding(year), nrows=0).columns
    found = {}
    for std, words in COLUMN_KEYWORDS.items():
        hits = [c for c in cols if any(w in c for w in words)]
        if len(hits) > 1:
            raise ValueError(f"{year}: '{std}' 후보가 여러 개 {hits}")
        if hits:
            found[hits[0]] = std
    return found


def load_year(year: int, columns=None) -> pd.DataFrame:
    """표준 이름으로 한 연도를 읽는다. columns를 주면 그 변수만 (없는 변수는 무시)."""
    cmap = column_map(year)
    if columns is not None:
        cmap = {k: v for k, v in cmap.items() if v in columns}
    df = pd.read_csv(raw_path(year), encoding=encoding(year), usecols=list(cmap))
    return df.rename(columns=cmap)


def unify_age_code(age_code: pd.Series, year: int) -> pd.Series:
    """연령대코드를 2014년 이후 체계(5=20~24세 … 18=85세+)로 통일한다.
    2013년까지는 1=20~24세 … 14=85세+ 이므로 4를 더한다 (원자료 코드 범위로 확인: ~2013 1~14, 2014~ 5~18)."""
    return age_code + 4 if year <= 2013 else age_code


AGE_LABELS = {c: (f"{(c - 1) * 5}~{(c - 1) * 5 + 4}세" if c < 18 else "85세+") for c in range(5, 19)}


# ---- 신장·체중 구간 코딩 (EDA 결과, docs/가설설정.md 8절 D1·D2) ----
# 공단 매뉴얼: 5cm·5kg 내림 구간 (100~104cm → 100). 단 2014·2015 배포 파일만 올림 구간 (EDA E2: 분포 적합·공식 통계 대조)
CEIL_YEARS = {2014, 2015}


def bin_lower(values, year):
    """기록값 → 실제값 구간의 하한. 내림 연도 [v, v+5), 올림 연도 (v-5, v]."""
    import numpy as np
    return values - np.where(pd.Series(year).isin(CEIL_YEARS).to_numpy(), 5, 0)


def bmi_mid(height, weight, year):
    """구간 중간값 BMI (개인 단위 판정용, D1)."""
    return (bin_lower(weight, year) + 2.5) / ((bin_lower(height, year) + 2.5) / 100) ** 2


def bmi_prob(height, weight, year, lo=18.5, hi=25.0):
    """신장·체중 칸 안에서 실제값이 고르게 분포한다고 가정할 때 lo ≤ BMI < hi 일 확률 (비율 지표용, D1)."""
    import numpy as np
    g = np.linspace(0.05, 4.95, 50)
    key = pd.DataFrame({"h": np.asarray(bin_lower(height, year), float), "w": np.asarray(bin_lower(weight, year), float)})
    uniq = key.drop_duplicates().dropna()
    prob = {}
    for h, w in uniq.itertuples(index=False):
        H, W = np.meshgrid((h + g) / 100, w + g)
        b = W / H ** 2
        prob[(h, w)] = ((b >= lo) & (b < hi)).mean()
    return pd.Series([prob.get(k, np.nan) for k in zip(key.h, key.w)], index=getattr(height, "index", None))
