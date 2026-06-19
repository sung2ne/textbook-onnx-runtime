"""locust CSV 결과를 읽어 SLO 달성 여부를 판단합니다."""
import csv
import sys


SLO = {
    "p95_ms": 500,       # p95 지연시간 목표 (ms)
    "rps_min": 10,       # 최소 RPS
    "failure_pct": 0.1,  # 최대 실패율 (%)
}


def check_slo(stats_file: str) -> bool:
    with open(stats_file) as f:
        rows = list(csv.DictReader(f))

    # /detect 행만 추출
    detect_rows = [r for r in rows if r["Name"] == "/detect"]
    if not detect_rows:
        print("결과 없음")
        return False

    row = detect_rows[0]
    p95 = float(row["95%"])
    rps = float(row["Requests/s"])
    failure_pct = float(row["Failure Count"]) / float(row["Request Count"]) * 100

    print(f"p95:         {p95:.0f}ms (목표: {SLO['p95_ms']}ms)")
    print(f"RPS:         {rps:.1f} (목표: {SLO['rps_min']}+)")
    print(f"실패율:      {failure_pct:.2f}% (목표: {SLO['failure_pct']}% 이하)")

    passed = (
        p95 <= SLO["p95_ms"]
        and rps >= SLO["rps_min"]
        and failure_pct <= SLO["failure_pct"]
    )
    print("SLO:", "달성" if passed else "미달")
    return passed


if __name__ == "__main__":
    ok = check_slo(sys.argv[1])
    sys.exit(0 if ok else 1)
