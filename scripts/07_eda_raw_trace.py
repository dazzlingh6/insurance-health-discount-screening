"""V4 원자료 역추적.

V4: EDA에서 이상해 보인 값을 원자료 CSV의 해당 행까지 거슬러 확인한다.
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
