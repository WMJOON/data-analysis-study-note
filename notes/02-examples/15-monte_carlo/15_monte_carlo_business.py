"""
15. 몬테카를로 시뮬레이션으로 보는 사업 수익성 (영업이익의 확률분포)
- 외부 패키지 없이 Python 표준 라이브러리(math, random, statistics)만으로 실행 가능
- 영업이익 = 판매량 x (판매단가 - 단위원가) - 고정비
"""
import math
import random
import statistics

PRICE = 20_000  # 판매단가(원, 고정)


def quantile(sorted_xs: list[float], q: float) -> float:
    """정렬된 표본의 q 분위수 (선형 보간)"""
    pos = (len(sorted_xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def simulate(
    n: int = 10_000,
    vol_mean: float = 7_000,
    vol_sd: float = 1_200,
    cost_mean: float = 7_500,
    cost_sd: float = 2_600,
    fixed: float = 75_000_000,
    seed: int = 42,
    rho: float = 0.0,
) -> list[float]:
    """판매량·단위원가를 정규분포로 뽑아 월간 영업이익 n개를 만든다.
    rho: 판매량-단위원가 상관계수(0이면 독립). 음수는 '많이 팔수록 원가가 낮은' 규모의 경제.
    """
    rng = random.Random(seed)
    profits = []
    for _ in range(n):
        z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
        z_cost = rho * z1 + math.sqrt(1 - rho**2) * z2
        volume = max(0.0, vol_mean + vol_sd * z1)  # 판매량 음수 방지
        cost = max(0.0, cost_mean + cost_sd * z_cost)  # 원가 음수 방지
        profits.append(volume * (PRICE - cost) - fixed)
    return profits


def summary(profits: list[float]) -> dict[str, float]:
    s = sorted(profits)
    return {
        "mean": statistics.fmean(profits),
        "loss_prob": sum(p < 0 for p in profits) / len(profits),
        "p5": quantile(s, 0.05),
        "p95": quantile(s, 0.95),
    }


def man(won: float) -> str:
    """원 → 만원 문자열"""
    return f"{won / 10_000:,.0f}만"


def histogram(profits: list[float], bins: int = 12) -> None:
    """텍스트 히스토그램 (적자 구간은 '-', 흑자 구간은 '#')"""
    lo, hi = min(profits), max(profits)
    width = (hi - lo) / bins
    counts = [0] * bins
    for p in profits:
        counts[min(int((p - lo) / width), bins - 1)] += 1
    peak = max(counts)
    for i, c in enumerate(counts):
        start, end = lo + i * width, lo + (i + 1) * width
        mark = "-" if (start + end) / 2 < 0 else "#"
        print(f"  {man(start):>8} ~ {man(end):>8} | {mark * round(40 * c / peak)} {c / len(profits):.1%}")


def main() -> None:
    print("=== 예제 1. 일반 계산 vs 몬테카를로 ===")
    point = 10_000 * (PRICE - 12_000) - 50_000_000
    print(f"일반 계산: 10,000개 x (20,000-12,000) - 5,000만 = {man(point)}원 (결과 1개)")

    base = simulate()
    sm = summary(base)
    print("\n=== 예제 2. 10,000회 시뮬레이션 (판매량 N(7000,1200), 단위원가 N(7500,2600), 고정비 7,500만) ===")
    print(f"기대 영업이익 {man(sm['mean'])}원 · 적자 확률 {sm['loss_prob']:.1%} · "
          f"하위 5% {man(sm['p5'])}원 · 상위 5% {man(sm['p95'])}원")
    print("영업이익 분포:")
    histogram(base)

    print("\n=== 예제 3. 판매량 표준편차 민감도 (평균은 7,000개로 동일) ===")
    print(f"{'판매량 σ':>10} | {'기대이익':>10} | {'적자확률':>8} | {'하위5%':>10}")
    for sd in (0, 600, 1_200, 2_400):
        r = summary(simulate(vol_sd=sd))
        print(f"{sd:>9,}개 | {man(r['mean']):>9}원 | {r['loss_prob']:>8.1%} | {man(r['p5']):>9}원")

    print("\n=== 예제 4. 어떤 변수가 결과를 흔드는가 (한 변수만 변동, 나머지 고정) ===")
    only_vol = summary(simulate(cost_sd=0))
    only_cost = summary(simulate(vol_sd=0))
    print(f"판매량만 변동 : 적자확률 {only_vol['loss_prob']:.1%}, 5~95% 폭 {man(only_vol['p95'] - only_vol['p5'])}원")
    print(f"단위원가만 변동: 적자확률 {only_cost['loss_prob']:.1%}, 5~95% 폭 {man(only_cost['p95'] - only_cost['p5'])}원")

    print("\n=== 예제 5. 반복 횟수와 수렴 (대수의 법칙) ===")
    print(f"{'시행 횟수':>10} | {'기대이익':>10} | {'적자확률':>8}")
    for n in (100, 1_000, 10_000, 100_000):
        r = summary(simulate(n=n, seed=7))
        print(f"{n:>10,} | {man(r['mean']):>9}원 | {r['loss_prob']:>8.1%}")

    print("\n=== 예제 6. 변수 간 의존관계 (판매량-단위원가 상관) ===")
    print(f"{'상관계수 ρ':>10} | {'기대이익':>10} | {'적자확률':>8} | {'하위5%':>10}")
    for rho in (-0.7, 0.0, 0.7):
        r = summary(simulate(rho=rho))
        print(f"{rho:>10.1f} | {man(r['mean']):>9}원 | {r['loss_prob']:>8.1%} | {man(r['p5']):>9}원")


if __name__ == "__main__":
    main()
