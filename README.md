# 보험사 건강인 할인 기준의 선별 성능 평가

질문: 보험사의 건강인 할인 기준(비흡연 + 혈압 ≤139/89 + BMI 18.5~25)은 건강한 사람과 대사 위험군을 제대로 구분하는가?
데이터: 국민건강보험공단 건강검진정보 2009년 ~ 2017년 (연 100만 명, 약 899만 명). 최종 보고서는 `final/최종보고서.pdf`.

## 1. 환경
- Windows 11, Python 3 (Anaconda). 확인한 버전: pandas 2.3.3, duckdb 2.0.1
- `pip install pandas pyarrow duckdb numpy scipy scikit-learn matplotlib`
- 보고서 PDF 변환(선택): pandoc 3.x + Edge/Chrome 헤드리스 인쇄

## 2. 원자료 준비 (용량 2.1GB라 레포에 넣지 않음)
공공데이터포털 「국민건강보험공단_건강검진정보」 연도별 CSV를 `data/raw/건강검진정보_<연도>.csv`로 둔다. 다운로드 주소·인코딩·연도별 주의사항은 `data/README.md`. **`data/raw/`는 수정하지 않는다.**

## 3. 실행 순서 (프로젝트 폴더에서)
```
python scripts/04_preprocess.py            # → data/processed/health_2009_2017.parquet, reports/preprocess_log.csv
python scripts/05_eda.py                   # EDA → reports/eda/
python scripts/06_eda_verify_duckdb.py     # DuckDB 독립 재계산 (90/90)
python scripts/07_eda_trace_and_handcalc.py
python scripts/08_check_handcalc.py        # 손계산 대조 (36/36)
python scripts/09_confirmatory.py          # H1~H4 확증 → reports/confirmatory/
python scripts/10_verify_confirmatory_duckdb.py   # (6/6)
python scripts/11_posthoc.py               # 사후(판정에 미사용) → reports/posthoc/
python scripts/12_posthoc_auc_boot.py
python scripts/13_evaluation.py            # 선별 성능표 → reports/evaluation/
python scripts/14_nonrisk_exclusion.py
python scripts/15_robustness.py            # R1~R4 → reports/robustness/
python scripts/17_threshold_rule.py        # 고정 기준값 규칙(T)
python scripts/16_verify_posthoc_duckdb.py # 사후·강건성 DuckDB 대조 (91/91)
python scripts/18_build_report.py          # 최종 보고서 마크다운 조립 → final/
```
`01~03`은 원자료 점검·연도 선택 근거(`reports/year_selection/`)다.

## 4. 재현 확인용 핵심 수치 (2017)
| 수치 | 값 | 파일 |
|---|---|---|
| 위험군이 할인을 받는 비율 | 15.2% | `reports/confirmatory/H1_by_year.csv` |
| 위험군이 아닌 사람이 할인을 받는 비율 | 49.7% | `reports/evaluation/E_rule_performance_2017.csv` |
| 20~64세 여성 WHtR<0.5 교체 시 두 비율 | 22.7→14.4%, 65.7→67.9% | `reports/robustness/T_*.csv` |

## 4-1. 재실행 확인 (2026-12-18 23:25~23:41)
- 위 순서(04→17→16)를 처음부터 다시 실행했다. 14단계 모두 exit 0, 총 약 14분(가장 긴 단계는 09 확증 분석 283초).
- 재생성한 parquet은 기존 파일과 완전히 같았다(9,000,000행).
- 결과 CSV를 기존 결과와 대조한 결과 **59/59 일치**. DuckDB 사후 검증은 91/91 일치.
- 재실행 중 발견한 문제가 1건 있었다. `05_eda.py`의 E4 `수축기 135~139` 열이 0.0으로 나왔다. `Series.between` 대신 명시적 비교(`>=`, `<=`)로 고쳐 다시 실행했고, 기존 값(7.58~8.77%)과 일치했다. 원자료 parquet에서 따로 계산한 값도 같았다.

## 4-2. 레포에 넣지 않은 것
- 원자료 CSV·전처리 parquet: 용량 초과. 2절대로 받아 `04_preprocess.py`부터 실행하면 재생성된다.
- 문헌·보험 약관 원문 PDF: 저작권. 인용 목록은 최종 보고서 참고문헌과 `docs/references/insurance/보험_00_출처목록.md`.

## 5. 규칙
- 무작위 요소 seed 20261203 고정. 판정 기준은 `docs/가설설정.md`(P2)에 고정.
- 데이터 코드의 의미와 분석 규칙은 `CLAUDE.md`. 단계별 문서는 `docs/`, 진행 요약은 `docs/진행상황_정리.md`.
