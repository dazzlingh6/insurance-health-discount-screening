"""(5) 사후·성능 수치 독립 재계산 (DuckDB SQL, 원자료 CSV 2017 직접, 컬럼 위치 기반 — pandas 파이프라인 미사용).

대상: 5.5절 성능표(현행 BMI 규칙 민감도·특이도·균형정확도, WHtR 같은 인원), 14번 비위험군 제외 이유 분해,
      15번 R1 IDF·여성 허리 80 정의.
확률 BMI는 SQL에서 5cm·5kg 칸 안 50×50 격자 평균으로 따로 구현했다.
같은 인원 WHtR은 동점 처리 방식이 달라(pandas: 고정 무작위 순서, SQL: hash 순서) 허용오차를 0.1%p로 둔다.
보고서 CSV 값은 소수 첫째 자리로 반올림돼 있어 나머지 허용오차는 0.06%p다.
"""
import duckdb
import pandas as pd
from common import ROOT, REPORTS

RAW = ROOT / "data" / "raw"
POS = {"sex": 2, "age": 3, "h": 5, "w": 6, "waist": 7, "sbp": 12, "dbp": 13, "fbg": 14, "tc": 15, "tg": 16, "hdl": 17, "smk": 25}
con = duckdb.connect()
src = f"read_csv('{(RAW / '건강검진정보_2017.csv').as_posix()}', encoding='cp949', header=true, all_varchar=true)"
cols = con.sql(f"select * from {src} limit 0").columns
n = {k: f'try_cast("{cols[i]}" as double)' for k, i in POS.items()}

con.sql(f"""create table b as
with r as (select {n['sex']} sex, {n['age']} age, {n['h']} h, {n['w']} w,
        case when {n['waist']} between 40 and 200 then {n['waist']} end waist,
        {n['sbp']} sbp0, {n['dbp']} dbp0, {n['fbg']} fbg, {n['tc']} tc, {n['tg']} tg, {n['hdl']} hdl0, {n['smk']} smk from {src}),
c as (select *, case when sbp0 between 60 and 300 and dbp0 between 30 and 200 and dbp0 < sbp0 then sbp0 end sbp,
                case when sbp0 between 60 and 300 and dbp0 between 30 and 200 and dbp0 < sbp0 then dbp0 end dbp,
                case when hdl0 between 5 and 200 and (tc is null or hdl0 < tc) then hdl0 end hdl from r)
select *, (case when sex=1 then waist>=90 else waist>=85 end)::int cw, (sbp>=130 or dbp>=85)::int cb,
          (fbg>=100)::int cg, (tg>=150)::int ct, (case when sex=1 then hdl<40 else hdl<50 end)::int chl,
          (case when sex=1 then waist>=90 else waist>=80 end)::int cw80,
          (smk<>3 and sbp<=139 and dbp<=89)::int gate, waist/(h+2.5) whtr
from c where smk is not null and sbp is not null and h is not null""")
con.sql("""create table g as select h, w, avg(case when (w+0.05+0.1*j)/power((h+0.05+0.1*i)/100,2) >= 18.5
              and (w+0.05+0.1*j)/power((h+0.05+0.1*i)/100,2) < 25 then 1.0 else 0.0 end) p
           from (select distinct h, w from b), range(50) t1(i), range(50) t2(j) group by h, w""")
con.sql("""create table d as select b.*, cw+cb+cg+ct+chl nm, (cw+cb+cg+ct+chl>=3)::double mets,
             (cb+cg+ct+chl>=2)::double nonwaist, (cw80=1 and cb+cg+ct+chl>=2)::double idf,
             (cw80+cb+cg+ct+chl>=3)::double f80, gate*g.p disc
           from b join g using (h, w) where cw+cb+cg+ct+chl is not null""")
# 같은 인원 WHtR: 성별로 현행 기대 할인 인원 N만큼 통과자 중 WHtR 낮은 순
con.sql("""create table s as select d.*, (rk <= nn)::double dw from (
             select *, row_number() over (partition by sex order by case when gate=1 and whtr is not null then whtr else 1e9 end,
                                          hash(h, w, waist, age, sbp, dbp, fbg, tg)) rk,
                       round(sum(disc) over (partition by sex)) nn from d) d""")


def perf(col_disc, y, where="true"):
    r = con.sql(f"""select sum((1-{col_disc})*{y})/sum({y}) sens, sum({col_disc}*(1-{y}))/sum(1-{y}) spec
                    from s where {where}""").fetchall()[0]
    return 100 * r[0], 100 * r[1], 50 * (r[0] + r[1])


chk = []
E = pd.read_csv(REPORTS / "evaluation" / "E_rule_performance_2017.csv")
R1 = pd.read_csv(REPORTS / "robustness" / "R1_definitions_2017.csv")
NR = pd.read_csv(REPORTS / "evaluation" / "E_nonrisk_exclusion_2017.csv")


def add(label, sql_v, ref_v, tol):
    chk.append({"항목": label, "DuckDB": round(sql_v, 3), "보고서 CSV": ref_v, "차이": round(sql_v - ref_v, 3),
                "허용오차": tol, "판정": "PASS" if abs(sql_v - ref_v) <= tol else "FAIL"})


for pop, wh in [("전체", "true"), ("남", "sex=1"), ("여", "sex=2")]:
    for oc, y, Eoc in [("대사증후군", "mets", "대사증후군"), ("비허리 대사이상", "nonwaist", "비허리 대사이상")]:
        for rule, col, tol in [("BMI 18.5~25 (현행·주 기준)", "disc", 0.06), ("WHtR 낮은 순 (같은 인원)", "dw", 0.1)]:
            ref = E[(E.대상 == pop) & (E.정답 == Eoc) & (E.규칙 == rule)].iloc[0]
            se, sp, ba = perf(col, y, wh)
            add(f"5.5 {pop}/{oc}/{rule[:6]} 민감도", se, ref["민감도%"], tol)
            add(f"5.5 {pop}/{oc}/{rule[:6]} 특이도", sp, ref["특이도%"], tol)
            add(f"5.5 {pop}/{oc}/{rule[:6]} 균형정확도", ba, ref["균형정확도%"], tol)

# 14번: 위험군이 아닌 사람이 할인을 못 받는 이유
for pop, wh in [("전체", "true"), ("남", "sex=1"), ("여", "sex=2")]:
    r = con.sql(f"""select avg(disc)*100, avg((smk=3)::int)*100, avg((smk<>3 and (sbp>139 or dbp>89))::int)*100,
                    avg(case when gate=1 then 1-disc/gate else 0 end)*100 from s where mets=0 and {wh}""").fetchall()[0]
    ref = NR[NR.대상 == pop].iloc[0]
    for v, c in zip(r, ["할인%", "흡연 제외%", "혈압 제외%", "BMI 제외%"]):
        add(f"14 {pop} {c}", v, ref[c], 0.06)

# R1 다른 정의: 현행 규칙에서 위험군이 할인을 받는 비율(놓친 위험군)과 같은 인원 WHtR
for pop, wh in [("전체", "true"), ("남", "sex=1"), ("여", "sex=2")]:
    for y, lab in [("idf", "IDF 2005 아시아 (허리 필수)"), ("f80", "NCEP + 여성 허리 80")]:
        for rule, col, tol in [("BMI 18.5~25 (현행)", "disc", 0.06), ("WHtR 낮은 순 (같은 인원)", "dw", 0.1)]:
            ref = R1[(R1.대상 == pop) & (R1.정답 == lab) & (R1.규칙 == rule)].iloc[0]
            se, sp, ba = perf(col, y, wh)
            add(f"R1 {pop}/{lab[:8]}/{rule[:6]} 놓친 위험군", 100 - se, ref["놓친 위험군%"], tol)
            add(f"R1 {pop}/{lab[:8]}/{rule[:6]} 특이도", sp, ref["특이도%"], tol)

# C4: 보험사별 BMI 범위에서 위험군이 할인을 받는 비율 (H1 민감도 분석, 09_confirmatory)
H1S = pd.read_csv(REPORTS / "confirmatory" / "H1_sensitivity_2017.csv")
for lo, hi, lab in [(17, 26, "BMI 삼성 17~26"), (18, 27.0, "BMI 교보·알리안츠 18~26.9"), (20, 28.0, "BMI 4개사 20~27.9")]:
    v = con.sql(f"""with gg as (select h, w, avg(case when (w+0.05+0.1*j)/power((h+0.05+0.1*i)/100,2) >= {lo}
                       and (w+0.05+0.1*j)/power((h+0.05+0.1*i)/100,2) < {hi} then 1.0 else 0.0 end) p
                    from (select distinct h, w from b), range(50) t1(i), range(50) t2(j) group by h, w)
                 select 100*avg(s.gate*gg.p) from s join gg using (h, w) where s.mets=1""").fetchall()[0][0]
    add(f"C4 {lab} 위험군이 할인을 받는 비율", v, H1S[H1S.분석 == lab]["주지표%"].iloc[0], 0.01)

# 고정 기준값 규칙(17번): 2016 원자료로 기준값을 SQL에서 따로 구해 2017에 적용 (여성·남성 × 전체·20~64세)
src16 = f"read_csv('{(RAW / '건강검진정보_2016.csv').as_posix()}', encoding='cp949', header=true, all_varchar=true)"
c16 = con.sql(f"select * from {src16} limit 0").columns
m16 = {k: f'try_cast("{c16[i]}" as double)' for k, i in POS.items()}
con.sql(f"""create table b16 as
with r as (select {m16['sex']} sex, {m16['age']} age, {m16['h']} h, {m16['w']} w,
        case when {m16['waist']} between 40 and 200 then {m16['waist']} end waist,
        {m16['sbp']} sbp0, {m16['dbp']} dbp0, {m16['fbg']} fbg, {m16['tc']} tc, {m16['tg']} tg, {m16['hdl']} hdl0, {m16['smk']} smk from {src16}),
c as (select *, case when sbp0 between 60 and 300 and dbp0 between 30 and 200 and dbp0 < sbp0 then sbp0 end sbp,
                case when sbp0 between 60 and 300 and dbp0 between 30 and 200 and dbp0 < sbp0 then dbp0 end dbp,
                case when hdl0 between 5 and 200 and (tc is null or hdl0 < tc) then hdl0 end hdl from r)
select sex, age, h, w, waist/(h+2.5) whtr, (smk<>3 and sbp<=139 and dbp<=89)::int gate,
       (case when sex=1 then waist>=90 else waist>=85 end)::int + (sbp>=130 or dbp>=85)::int + (fbg>=100)::int
       + (tg>=150)::int + (case when sex=1 then hdl<40 else hdl<50 end)::int nm
from c where smk is not null and sbp is not null and h is not null""")
con.sql("""create table d16 as select b16.*, gate*g16.p disc from b16 join (
             select h, w, avg(case when (w+0.05+0.1*j)/power((h+0.05+0.1*i)/100,2) >= 18.5
               and (w+0.05+0.1*j)/power((h+0.05+0.1*i)/100,2) < 25 then 1.0 else 0.0 end) p
             from (select distinct h, w from b16), range(50) t1(i), range(50) t2(j) group by h, w) g16 using (h, w)
           where nm is not null""")
T = pd.read_csv(REPORTS / "robustness" / "T_threshold_rule_2010_2017.csv")
for sx, sl in [(1, "남"), (2, "여")]:
    for an, amax in [("전체 연령", 18), ("20~64세", 13)]:
        N = con.sql(f"select round(sum(disc)) from d16 where sex={sx} and age<={amax}").fetchall()[0][0]
        cut = con.sql(f"""select whtr from (select whtr, row_number() over (order by whtr) rk from d16
                          where sex={sx} and age<={amax} and gate=1 and whtr is not null) where rk={int(N)}""").fetchall()[0][0]
        for oc, y in [("대사증후군", "mets"), ("비허리 대사이상", "nonwaist")]:
            r = con.sql(f"""select 100*sum((whtr<={cut} and gate=1 and whtr is not null)::int*{y})/sum({y}),
                                   100*sum((whtr<={cut} and gate=1 and whtr is not null)::int*(1-{y}))/sum(1-{y})
                            from s where sex={sx} and age<={amax}""").fetchall()[0]
            ref = T[(T["적용 연도"] == 2017) & (T.대상 == f"{sl} {an}") & (T.정답 == oc) & (T.규칙 == "WHtR < 전년도 기준값")].iloc[0]
            add(f"T {sl} {an}/{oc} 기준값규칙 놓친 위험군", r[0], ref["놓친 위험군%"], 0.06)
            add(f"T {sl} {an}/{oc} 기준값규칙 특이도", r[1], ref["특이도%"], 0.06)

t = pd.DataFrame(chk)
t.to_csv(REPORTS / "robustness" / "V_duckdb_posthoc_check.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(t.to_string(index=False))
print(f"\n일치 {int((t.판정 == 'PASS').sum())}/{len(t)}")
