"""V4 원자료 역추적 + V3 손계산 시트 생성.

V4: EDA에서 이상해 보인 값을 원자료 CSV의 해당 행까지 거슬러 확인한다.
V3: 원자료에서 12개 행을 골라 docs/EDA_손계산시트.csv로 만든다. 빈 칸은 사용자가 직접 계산해 채우고,
    08_check_handcalc.py로 코드 결과와 맞춰 본다. (정답은 이 스크립트가 출력하지 않는다)
전처리 parquet은 연도 순서대로 이어 붙였으므로 전역 행 번호 = (연도-2009)×1,000,000 + 원자료 행 번호.
"""
import pandas as pd
from common import ROOT, PROCESSED, column_map, raw_path, encoding

OUT = ROOT / "reports" / "eda"


def raw_row(year, i):
    cm = column_map(year)
    r = pd.read_csv(raw_path(year), encoding=encoding(year), skiprows=range(1, i + 1), nrows=1)
    return r.rename(columns=cm)


# ---------------- V4 ----------------
traces = []
# (1) 2009년 LDL 7080: 전처리 결과 3번째 행
r = raw_row(2009, 2)
traces.append({"항목": "2009 LDL 이상값", "원자료 행": 2,
               "원자료 값": f"TC={r.tc[0]}, HDL={r.hdl[0]}, TG={r.tg[0]}, LDL={r.ldl[0]}",
               "확인": "원자료부터 LDL>TC (입력 오류). LDL은 가설에 쓰지 않음 → 처리 불필요, 기록만"})
# (2) 2014년 신장 분포 이동: 원자료 파일 자체의 값인지 (전처리 변환이 아닌지)
raw14 = pd.read_csv(raw_path(2014), encoding=encoding(2014), usecols=[5, 6])
raw13 = pd.read_csv(raw_path(2013), encoding=encoding(2013), usecols=[5, 6])
traces.append({"항목": "2014 신장·체중 이동", "원자료 행": "파일 전체",
               "원자료 값": f"평균 신장 2013={raw13.iloc[:, 0].mean():.2f}, 2014={raw14.iloc[:, 0].mean():.2f}; "
                        f"체중 2013={raw13.iloc[:, 1].mean():.2f}, 2014={raw14.iloc[:, 1].mean():.2f}",
               "확인": "원자료 단계에서 이미 이동 → 전처리 오류 아님, 공단 배포 파일의 코딩 차이"})
# (3) 2016년만 신장 값에 5의 배수가 아닌 값
raw16 = pd.read_csv(raw_path(2016), encoding=encoding(2016), usecols=[5])
h16 = raw16.iloc[:, 0]
traces.append({"항목": "2016 신장 '5의 배수 아님' 0.09%", "원자료 행": f"결측 {h16.isna().sum()}건 / 5의 배수 아닌 실제 값 {(h16.notna() & (h16 % 5 != 0)).sum()}건",
               "원자료 값": f"2016 체중 결측 {raw16.shape[0] - pd.read_csv(raw_path(2016), encoding=encoding(2016), usecols=[6]).iloc[:, 0].notna().sum()}건",
               "확인": "처음 탐색에서 '구간화 안 된 값'으로 본 것은 결측(NaN % 5 ≠ 0)이었음 → 해석 정정"})
pd.DataFrame(traces).to_csv(OUT / "V4_raw_trace.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(traces).to_string())

# ---------------- V3 ----------------
df = pd.read_parquet(PROCESSED / "health_2009_2017.parquet",
                     columns=["year", "sex", "age_code", "height", "weight", "waist", "sbp", "dbp", "smk"])
picks = []
rng = 20261203
rules = [  # (설명, 조건) — 경계 근처 사례를 일부러 넣는다
    ("2013 여성 20~39세 155cm·60kg 칸", (df.year == 2013) & (df.sex == 2) & df.age_code.between(5, 8) & (df.height == 155) & (df.weight == 60)),
    ("2014 남성 (올림 코딩 연도)", (df.year == 2014) & (df.sex == 1) & (df.height == 175) & (df.weight == 75)),
    ("2015 여성 (올림 코딩 연도)", (df.year == 2015) & (df.sex == 2) & (df.height == 160) & (df.weight == 60)),
    ("2017 수축기 정확히 130", (df.year == 2017) & (df.sbp == 130)),
    ("2017 수축기 139·이완기 89 (할인 경계)", (df.year == 2017) & (df.sbp == 139) & (df.dbp == 89)),
    ("2017 여성 허리 정확히 85", (df.year == 2017) & (df.sex == 2) & (df.waist == 85)),
    ("2017 남성 허리 정확히 90", (df.year == 2017) & (df.sex == 1) & (df.waist == 90)),
    ("2009 영문 컬럼 연도", (df.year == 2009)),
    ("2012 연령코드 구체계 20~24세", (df.year == 2012) & (df.age_code == 5)),
    ("2016 무작위", (df.year == 2016)),
    ("2017 여성 현재흡연", (df.year == 2017) & (df.sex == 2) & (df.smk == 3)),
    ("2011 무작위", (df.year == 2011)),
]
for k, (desc, m) in enumerate(rules):
    gi = df[m].sample(1, random_state=rng + k).index[0]
    y = int(df.year[gi]); i = int(gi) - (y - 2009) * 1_000_000
    r = raw_row(y, i)
    picks.append({"사례": desc, "연도": y, "원자료_행번호": i, "성별": r.sex[0], "연령대코드_원자료": r.age_code[0],
                  "신장": r.height[0], "체중": r.weight[0], "허리": r.waist[0], "수축기": r.sbp[0], "이완기": r.dbp[0],
                  "공복혈당": r.fbg[0], "중성지방": r.tg[0], "HDL": r.hdl[0], "흡연": r.smk[0],
                  # ↓ 사용자가 직접 계산해 채울 칸
                  "[손]연령_통일코드": "", "[손]BMI_하한값": "", "[손]BMI_중간값": "",
                  "[손]복부비만": "", "[손]혈압": "", "[손]혈당": "", "[손]중성지방": "", "[손]저HDL": "",
                  "[손]요소개수": "", "[손]메모": ""})
sheet = ROOT / "docs" / "EDA_손계산시트.csv"
pd.DataFrame(picks).to_csv(sheet, index=False, encoding="utf-8-sig")
print("손계산 시트:", sheet)
