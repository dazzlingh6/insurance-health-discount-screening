"""기말 최종 보고서 조립: 기존 단계 문서(docs/)를 권장 목차 1~8장으로 엮어 final/최종보고서.md 생성.
수치는 새로 계산하지 않는다. 모든 수치는 각 단계 문서·reports/ CSV에서 온 것이다(사후 핵심 그림 1개만 문서 수치로 그림)."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final"
OUT.mkdir(exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def read(p):
    return (ROOT / p).read_text(encoding="utf-8").splitlines()


def section(path, heading, demote=1):
    """heading으로 시작하는 줄부터 같은/상위 수준 다음 제목 전까지. 제목은 demote만큼 내림."""
    lines = read(path)
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(heading))
    lvl = len(re.match(r"#+", lines[start]).group())
    end = len(lines)
    for j in range(start + 1, len(lines)):
        m = re.match(r"(#+) ", lines[j])
        if m and len(m.group(1)) <= lvl:
            end = j
            break
    out = []
    for l in lines[start:end]:
        if re.match(r"#+ ", l):
            l = "#" * demote + l
        out.append(l)
    while out and out[-1].strip() in ("", "---"):
        out.pop()
    return "\n".join(out) + "\n"


def img(path, cap):
    return f"\n![{cap}]({(ROOT / path).as_posix()})\n\n*그림: {cap} (`{path}`)*\n"


# 핵심 그림: 같은 할인 인원에서 BMI 규칙 vs WHtR 규칙 (값은 docs/결과해석_강건성.md 0·7절, 진행상황_정리.md 결론 3)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
groups = ["전체 성인\n(2017)", "20~64세 여성\n(고정 기준값 WHtR<0.5)"]
bmi_a, wht_a = [15.2, 22.7], [9.9, 14.4]
bmi_b, wht_b = [49.7, 65.7], [51.1, 67.9]
for ax, b, w, t in [(axes[0], bmi_a, wht_a, "위험군이 할인을 받는 비율 (낮을수록 좋음)"),
                    (axes[1], bmi_b, wht_b, "위험군이 아닌 사람이 할인을 받는 비율 (높을수록 좋음)")]:
    x = range(len(groups))
    ax.bar([i - 0.18 for i in x], b, 0.36, label="현행 BMI 18.5~25", color="#9aa5b1")
    ax.bar([i + 0.18 for i in x], w, 0.36, label="WHtR로 교체", color="#2b6cb0")
    for i in x:
        ax.text(i - 0.18, b[i] + 0.8, f"{b[i]}", ha="center", fontsize=9)
        ax.text(i + 0.18, w[i] + 0.8, f"{w[i]}", ha="center", fontsize=9)
    ax.set_xticks(list(x)); ax.set_xticklabels(groups, fontsize=9)
    ax.set_title(t, fontsize=10); ax.set_ylabel("%"); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_key_same_headcount.png", dpi=160)

parts = []
parts.append("""---
title: "보험사의 건강인 할인 기준은 건강한 사람과 대사 위험군을 제대로 구분하는가?"
subtitle: "건강검진 899만 명에 적용한 할인 기준의 선별 성능 평가 — 기말 최종 보고서"
author: "비즈니스 의사결정을 위한 빅데이터와 데이터 시각화 · 개인 스튜디오 프로젝트"
date: "2026-12-18"
---
""")

parts.append("""# 1. Executive Summary

**의사결정**: 보험사 상품개발팀·언더라이팅팀이 건강인 할인 기준(비흡연 + 혈압 ≤139/89 + BMI 18.5~25, 금감원 2017 공시)을 유지할지, BMI를 다른 지표로 바꿀지.

**데이터·방법**: 국민건강보험공단 건강검진 2009~2017(연 100만 명, 약 899만 명)의 개인마다 공개된 할인 기준을 적용하고, 대사증후군 위험군(5요소 중 3개 이상, 한국인 허리 기준) 여부와 교차했다. 할인 기준을 **선별검사**로 보고 두 방향 비율로 채점했다. 판정 기준은 결과를 보기 전(P2)에 문헌으로 고정했다.

| 핵심 결론 (2017) | 수치 | 확신도 | 출처 (파일) |
|---|---|---|---|
| C1 현행 기준에서 위험군이 할인을 받는 비율 | **15.2%** [15.05~15.36] (무작위 할인 시 약 43%, 위험군 중 할인 대상 = 1−민감도) → H1(>30%) 기각 | 높음 | `reports/confirmatory/H1_by_year.csv`, `reports/posthoc/P1_random_baseline.csv` |
| C2 위험군이 아닌 사람이 할인을 받는 비율 | **49.7%**. 위험군이 아닌 사람 중 BMI 범위 밖으로 빠지는 몫 23.6% (흡연 20.1·혈압 6.6은 의도된 제외) | 중간 (사후) | `reports/evaluation/E_nonrisk_exclusion_2017.csv` |
| C3 같은 할인 인원에서 20~64세 여성의 BMI를 WHtR < 0.5로 바꾸면 | 위험군이 할인을 받는 비율 22.7 → **14.4%**, 위험군이 아닌 사람이 할인을 받는 비율 65.7 → **67.9%** (두 비율 모두 개선, 전년도 기준값 규칙 8/8년) | 높음 | `reports/robustness/T_threshold_rule_2010_2017.csv`, `T_bootstrap_2017.csv` |
| C4 BMI 상한 27.9를 쓰는 4개사 | 위험군이 할인을 받는 비율 33.0% (32.95) | 중간 | `reports/confirmatory/H1_sensitivity_2017.csv` |
| C5 사각지대의 위치는 연령(특히 여성 고령), H2 지지 | Cohen's h 여 0.63, 남 0.37, 성별 0.10 | 높음 | `reports/confirmatory/H2_comparisons.csv` |
| C6 20~39세 위험 증가 | +0.37%p/년 [0.25~0.49] (부분 지지) | 낮음 | `reports/confirmatory/H3_trends.csv` |

확신도는 4항목(사전 계획·독립 재계산·강건성·주장 범위) 체크리스트로 매겼다(6장). "사후"는 결과를 본 뒤 추가한 분석이라 가설 판정에 쓰지 않았다.

**실행 제안**: (A1) 20~64세 여성의 BMI 조건을 WHtR < 0.5(검진기관 측정값만)로 교체한다. 6개월 병행 판정 후 **두 비율 모두 95% CI로 개선**되면 전환한다. (A2) BMI 상한 27.9 사용사는 25로 낮추는 안을 검토한다. (A3) 남성은 현행을 유지하고, 혈액검사 조건은 별도로 검증한다.

**검증**: 핵심 수치는 DuckDB로 원자료 CSV에서 독립 재계산했다(EDA 90/90, 확증 6/6, 사후·강건성 91/91). 공식 통계 대조 34/34, 손계산 36/36.
**한계**: 보험사 고객·손해율 데이터가 없어 주장 범위는 "이 기준을 성인 검진 인구에 적용하면"까지다. 인과나 손해율 효과는 주장하지 않는다.
""")
parts.append(img("final/fig_key_same_headcount.png", "같은 할인 인원에서 BMI 규칙과 WHtR 규칙의 두 비율 비교 (사후 성능 평가, 문서 수치)"))

# 2장
parts.append("\n# 2. 문제 정의\n")
parts.append("""> 제목 변경 이력: P1의 \"BMI가 정상이면 건강한 고객인가?\"는 답이 자명하다는 교수님 피드백(2026-12-11)을 받아 현재 제목으로 바꿨다. 사용자 판단으로 \"사각지대가 있는가(존재)\"가 아니라 \"얼마나 크고, 같은 조건의 대안이 더 나은가(크기·대안)\"로 질문을 바꿨다.
""")
parts.append(section("주제_문제정의.md", "## 1. 배경", 1))
ch2 = section("주제_문제정의.md", "## 2. 문제 정의", 1)
ch2 = ch2.split("### 가설")[0]  # P1 당시 '존재' 가설은 이력이라 제외. 현행 가설은 3장(P2 고정)
parts.append(ch2)
parts.append("""
## 왜 데이터로 풀 수 있는가
- 할인 기준은 **공개된 규칙**이다(금감원 2017 공시, 보험사별 BMI 범위). 규칙에 들어가는 변수(흡연·혈압·키·체중)와 정답(대사증후군 5요소: 허리·혈압·공복혈당·중성지방·HDL)이 **같은 사람의 건강검진 기록에 모두 있다.**
- 따라서 보험사 고객 데이터 없이도 "이 규칙을 성인 검진 인구에 적용하면 누가 할인을 받는가"를 900만 명 규모로 계산하고, 선별검사처럼 채점할 수 있다. 금감원 자료에 따르면 외부 검진 결과를 할인 심사에 낼 수 있어, 검진 기록은 실제 심사 입력과 같은 종류다.
- 데이터로 풀 수 없는 것(손해율, 가입자 구성, 행동 변화)은 주장하지 않는다(1.2 주장 범위).

## 이 주제를 고른 이유 (나의 배경)
- 나는 **융합보건학을 주전공**으로 공부하면서 데이터사이언스를 함께 배우고 있다. 대사증후군 진단 기준, 건강검진 체계, 선별검사의 민감도·특이도는 전공에서 배운 내용이다.
- 최근 학교 잡페어에서 **보험회사와 면담**하며 건강증진형 보험과 언더라이팅에 관심이 생겼다. 그 자리에서 보험사가 고객의 건강을 어떤 기준으로 판단하는지 궁금해졌다.
- 그래서 두 전공을 엮었다. **보건학 지식으로 보험사의 건강 판단 기준을 선별검사로 보고, 데이터사이언스로 900만 명 규모에서 채점하는** 주제를 정했다. 이 프로젝트의 핵심 틀인 "할인 규칙은 선별검사다"(나의 관점 1)는 전공에서 나왔다.

## 이 주제를 지켜 온 과정 (사용자 판단)
- 11/20 교수님은 "국가 보험은 소득 기준이라 민간보험이어야 하는데 데이터가 공개되지 않는다"고 지적하셨다. 나는 "너무 산으로 가는 것 같다, 주제를 새로 해야 하나"까지 고민했다. 그 뒤 **공개된 할인 규칙을 공단 검진 인구에 적용해 규칙 자체를 평가하는 방식**으로 주제를 지켰다.
- 11/27 교수님 피드백("평가와 검증에 잘 주의한다면 이 주제로 진행")을 받고 주제를 확정했다. 이후 모든 단계에 독립 재계산과 사전 고정 판정 기준을 붙였다.
- 12/04 나는 "애초에 기준이 BMI라면 사각지대는 당연히 생기는 것 아니냐"고 스스로 반문했다. 그래서 질문을 **존재에서 크기와 대안으로** 바꿨다. 12/11 교수님의 "제목이 자명하다"는 지적도 같은 방향이라 제목까지 바꿨다.
""")
parts.append(section("docs/본분석_가설검증.md", "## 나의 관점", 1))
parts.append(section("docs/본분석_가설검증.md", "## 1. 데이터와 보험사 기준의 연결", 1))

# 3장
parts.append("\n# 3. 데이터 수집·전처리\n")
parts.append(section("docs/본분석_가설검증.md", "## 4. 분석 방법", 1))
parts.append(section("docs/본분석_가설검증.md", "## 3. 가설과 판정 기준", 1))
parts.append("""
**연도 선택**: 2008년 이전은 필요한 변수가 없고, 2018년 이후는 20~30대 여성 지질검사가 0건이라 2009~2017을 본분석으로 정했다(사용자 결정, 근거 `docs/연도선택_근거.md`). 2019년은 흡연 코드가 1·2뿐이라 남성 연장 분석에서도 제외했다.

**전처리 전/후**: 원자료 CSV(`data/raw/`, 수정 안 함) → `scripts/04_preprocess.py` → `data/processed/health_2009_2017.parquet`. 연령 코드 통일(2013년 이전 +4), 2014·2015년 키·체중 올림 코딩 보정, BMI는 5cm·5kg 구간 안 균등분포 확률(`common.bmi_prob`)로 계산(개인 판정은 구간 중간값). 단계별 건수는 `reports/preprocess_log.csv`.

| 전처리 전 → 후 | 내용 | 근거 |
|---|---|---|
| 원자료 2009~2017 CSV 9개 (연 1,000,000행, 인코딩 cp949/utf-8-sig, 연도별 컬럼명 상이) | → parquet 1개 (약 900만 행 × 31열), 컬럼명·코드 통일 | `scripts/04_preprocess.py` |
| 연령 코드 1~14(2013년 이전) / 5~18(이후) | → 5~18로 통일 (+4) | `common.unify_age_code` |
| 2014·2015 키·체중 올림 구간 | → 내림 구간으로 보정. EDA에서 2013→2014 평균 키 점프로 발견 | `reports/eda/E2_ceiling_fit_*.csv` |
| BMI: 5cm·5kg 구간값이라 개인 BMI 불명 | → 구간 내 균등분포 확률(비율 계산), 구간 중간값(개인 판정). 공식 통계와 오차 남 0.4·여 1.2%p | `reports/eda/E2_obesity_*.csv` |
| 생리적으로 불가능한 값 | → 결측 처리. 9개 연도 합계: HDL 5~200 밖 6,109건, HDL ≥ 총콜레스테롤 158, 중성지방 416, 허리 40~200 밖 300, 총콜레스테롤 62, 공복혈당 14, 혈압 범위 밖·이완기 ≥ 수축기 15 | `reports/preprocess_log.csv` |
| 흡연 코드 1·2·3 | 현재흡연(3)만 할인 탈락으로 판정 | `CLAUDE.md` |
""")

# 4장
parts.append("\n# 4. 탐색과 시각화\n")
parts.append(section("docs/EDA_작업로그.md", "## 1. 협업 흐름 요약", 1))
parts.append(img("reports/eda/fig/E2_obesity_trend_vs_KOSSO.png", "확률 BMI 비만율과 대한비만학회 공식 통계 대조"))
parts.append(img("reports/eda/fig/E4_sbp_heaping_2009_vs_2017.png", "수축기 혈압 끝자리 쏠림 2009 vs 2017"))
parts.append(img("reports/eda/fig/E6_young_women_waist_by_bmi.png", "젊은 여성의 BMI 구간별 허리둘레"))
parts.append(section("docs/EDA_작업로그.md", "## 3. 결정", 1))
parts.append(section("docs/EDA_작업로그.md", "## 4. 검증 결과", 1))

# 5장
parts.append("\n# 5. 분석·가설 검증\n")
parts.append("""
## 방법 선택 이유 (로직)
- **예측 모델을 학습하지 않고 규칙을 채점했다.** 질문은 "더 잘 맞히는 모델이 있는가"가 아니라 "보험사가 이미 쓰는 공개 규칙이 위험군을 얼마나 가려내는가"다. 그래서 규칙을 선별검사로 보고 **민감도·특이도·무작위 대비 향상도·균형정확도**를 썼다. 위험군 비율이 15% 안팎이라 정확도 하나만 보면 오해가 생긴다.
- **p값 대신 효과 크기로 판정했다.** n이 100만이면 모든 차이가 유의하다. 그래서 문헌 기반 기준(H1 30%, Cohen's h 0.2, 0.4%p/년, AUC 차 0.03)을 P2에 고정했다.
- **같은 할인 인원으로 맞춰 비교했다.** 할인 범위를 넓히거나 변수를 더하면 성능은 당연히 달라진다(교수님 지적). 그래서 할인율을 같게 두고 지표 하나(BMI → WHtR)만 바꿨다.
- **학습·테스트 분리 대응**: 기준값은 **전년도 데이터로 정해 다음 해에 적용**했다(시간 분할, 2010~2017 8회). 문헌값 0.5(Ashwell 2012)와 데이터 기준값 0.498~0.505를 대조했다. 기준값을 같은 해에서 고르는 누수를 피하기 위해서다(6장 누수·과적합 점검).
- **변수 선별**: 규칙 변수는 공시된 할인 조건(흡연·혈압·BMI)만 썼다. 대안 비교에서도 몸 크기 지표 하나만 바꿨다. 허리는 정답(대사증후군)의 구성요소라 순환 위험이 있어, 허리를 뺀 정답(`nonwaist`)으로도 다시 채점했다.
""")
parts.append(section("docs/본분석_가설검증.md", "## 2. 사각지대의 정의", 1))
parts.append(section("docs/본분석_가설검증.md", "## 5. 가설 검증 결과", 1))
parts.append(img("reports/confirmatory/fig/H1_trend.png", "H1 위험군이 할인을 받는 비율 연도별 추이"))
parts.append(img("reports/confirmatory/fig/H3_trend.png", "H3 20~39세 대사 위험 추이"))
parts.append(img("reports/confirmatory/fig/H4_auc.png", "H4 지표별 AUC"))

# 6장
parts.append("\n# 6. 해석·강건성\n")
parts.append(section("docs/본분석_가설검증.md", "## 6. 강건성", 1))
parts.append(section("docs/결과해석_강건성.md", "## 2. 강건성 결과 요약", 1))
parts.append(section("docs/결과해석_강건성.md", "## 3. 독립 검증", 1))
parts.append(section("docs/결과해석_강건성.md", "## 4. 인과 검토", 1))
parts.append(section("docs/결과해석_강건성.md", "## 6. 결론별 확신도와 한계", 1))
parts.append(section("docs/본분석_가설검증.md", "## 9. 한계", 1))

# 7장
parts.append("\n# 7. 결론과 실행 제안\n")
parts.append(section("docs/결과해석_강건성.md", "## 0. 교수님 보고용 5줄 요약", 1))
parts.append(section("docs/결과해석_강건성.md", "## 7. 실행 제안", 1))

# 8장
parts.append((ROOT / "final/_ch8_ai_collab.md").read_text(encoding="utf-8"))
parts.append(section("docs/결과해석_강건성.md", "## 8. AI 협업·오류 정정 기록", 1))

# 부록
parts.append((ROOT / "final/_appendix.md").read_text(encoding="utf-8"))
parts.append(section("docs/본분석_가설검증.md", "## 출처", 1))
parts.append(section("docs/결과해석_강건성.md", "## 출처", 1))

md = "\n".join(parts)
(OUT / "최종보고서.md").write_text(md, encoding="utf-8")
print("written", len(md))
