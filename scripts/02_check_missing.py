"""대사증후군 판정에 필요한 5개 지표의 연도별 결측률(전체, 20~30대)을 계산한다."""
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
NEED = {  # 표준 이름: 원본 컬럼명에 들어 있는 키워드 후보
    "age": ["연령대", "AGE_GROUP"], "waist": ["허리둘레", "WAIST"],
    "sbp": ["수축기", "BP_HIGH"], "fbg": ["식전혈당", "BLDS"],
    "tg": ["트리글리세라이드", "TRIGLYCERIDE"], "hdl": ["HDL"],
}
out = []
for p in sorted(RAW.glob("건강검진정보_*.csv")):
    enc = "utf-8-sig" if p.name.endswith("2009.csv") else "cp949"
    cols = pd.read_csv(p, encoding=enc, nrows=0).columns
    pick = {k: next((c for c in cols if any(w in c for w in ws)), None) for k, ws in NEED.items()}
    df = pd.read_csv(p, encoding=enc, usecols=[c for c in pick.values() if c])
    df = df.rename(columns={v: k for k, v in pick.items() if v})
    young = df["age"].between(5, 8)  # 연령대코드 5~8 = 20~39세
    row = {"year": p.name[7:11], "n_20_30s": int(young.sum())}
    for k in ["waist", "fbg", "tg", "hdl"]:
        if k not in df: row[k] = "없음"; continue
        row[k] = f"{df[k].isna().mean():.0%}"
        row[k + "_2030"] = f"{df.loc[young, k].isna().mean():.0%}"
    out.append(row)
print(pd.DataFrame(out).to_string(index=False))
