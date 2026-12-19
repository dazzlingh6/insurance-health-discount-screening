"""data/raw 의 연도별 건강검진정보 CSV를 점검한다: 인코딩, 행 수, 컬럼, 기준년도."""
import csv, sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

def detect_encoding(path):
    head = path.open("rb").read(200_000)
    for enc in ("utf-8-sig", "cp949"):
        try:
            head.decode(enc); return enc
        except UnicodeDecodeError:
            # 잘린 멀티바이트 문자 때문일 수 있으니 끝을 조금 버리고 재시도
            try:
                head[:-4].decode(enc); return enc
            except UnicodeDecodeError:
                continue
    return "unknown"

rows = []
for p in sorted(RAW.glob("건강검진정보_*.csv")):
    enc = detect_encoding(p)
    with p.open(encoding=enc, errors="replace", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        first = next(r)
        n = 1 + sum(1 for _ in r)
    year_col = next((i for i, h in enumerate(header) if "기준" in h and "년" in h), None)
    rows.append((p.name, enc, n, len(header), first[year_col] if year_col is not None else "?", header))

for name, enc, n, ncol, yr, _ in rows:
    print(f"{name}\t{enc}\trows={n:,}\tcols={ncol}\t기준년도={yr}")

print("\n=== 컬럼 구성 (연도별로 다른 경우만 표시) ===")
groups = {}
for name, *_, header in rows:
    groups.setdefault(tuple(h.strip() for h in header), []).append(name[7:11])
for hdr, years in groups.items():
    print(f"\n[{', '.join(years)}] ({len(hdr)}개)")
    print(" | ".join(hdr))
