"""
Time Series 01. 요일 계절성 분해 전 vs 후 이상 탐지(Z-score) 비교
- 외부 패키지 없이 Python 표준 라이브러리만으로 실행 가능
"""
import math
import random


def mean_std(vals: list[float]) -> tuple[float, float]:
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / len(vals)
    return m, math.sqrt(v)


def main():
    rng = random.Random(42)
    # 8주(56일) 일매출: 평일 ~100, 주말(토/일) ~160 (강한 주간 계절성)
    # 40일차(토요일, idx=40): 장애로 매출이 160 -> 105로 급락! (원시 값만 보면 평일 수준이라 숨겨짐)
    # 45일차(목요일, idx=45): 장애로 매출이 100 -> 65로 급락!
    days = 56
    true_anomalies = {40, 45}
    series = []
    for d in range(days):
        dow = d % 7  # 0~4 평일, 5~6 주말
        base = 160.0 if dow >= 5 else 100.0
        val = base + rng.gauss(0, 5.0)
        if d == 40:
            val = 105.0  # 토요일 장애 (주말 평균 160 대비 -55 급락!)
        elif d == 45:
            val = 65.0   # 목요일 장애 (평일 평균 100 대비 -35 급락!)
        series.append(val)

    # 방법 1. 계절성 제거 없이 원시 Z-score (|z| >= 2.5)
    m_raw, s_raw = mean_std(series)
    raw_flags = {d for d, x in enumerate(series) if abs((x - m_raw) / s_raw) >= 2.5}

    # 방법 2. 요일별 평균(계절성) 제거 후 잔차 Z-score (|z| >= 2.5)
    dow_means = {}
    for dow in range(7):
        vals = [series[d] for d in range(days) if d % 7 == dow]
        # 이상치 영향 줄이기 위해 중앙값 사용
        vals_sorted = sorted(vals)
        dow_means[dow] = vals_sorted[len(vals_sorted) // 2]
    residuals = [series[d] - dow_means[d % 7] for d in range(days)]
    m_res, s_res = mean_std(residuals)
    res_flags = {d for d, r in enumerate(residuals) if abs((r - m_res) / s_res) >= 2.5}

    print("=== 시계열 이상 탐지: 원시 Z-score vs 요일 계절성 제거 후 잔차 Z-score ===")
    print(f"실제 장애일: {sorted(true_anomalies)} (40일차=토요일 105, 45일차=목요일 65)")
    for name, flags in [("원시 Z-score (계절성 미제거)", raw_flags), ("잔차 Z-score (요일 계절성 제거)", res_flags)]:
        tp = len(flags & true_anomalies)
        fp = len(flags - true_anomalies)
        fn = len(true_anomalies - flags)
        print(f"  {name:<30}: 탐지={sorted(flags)} | TP={tp}, FP={fp}, FN={fn}")


if __name__ == "__main__":
    main()
