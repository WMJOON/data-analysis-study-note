"""
16. 양면시장(Two-sided Market) 경제학 시뮬레이션 예제 (표준 라이브러리 전용)

Rochet & Tirole (2003, 2006) · Armstrong (2006)의 단순화 효용 모형으로
양면시장의 4대 핵심 메커니즘을 숫자로 확인합니다.

  U_A = v_A + alpha_A * n_B - p_A
  U_B = v_B + alpha_B * n_A - p_B
  pi  = p_A * n_A + p_B * n_B - C(n_A, n_B)

실행:
  python3 notes/02-examples/16-two_sided_market/16_two_sided_market_sim.py
"""
import math
import random


def solve_equilibrium(
    p_a: float,
    p_b: float,
    *,
    v_a: float = 2_000.0,
    v_b: float = 4_000.0,
    alpha_a: float = 60.0,
    alpha_b: float = 240.0,
    cap_a: float = 100.0,
    cap_b: float = 100.0,
    scale_a: float = 4_000.0,
    scale_b: float = 12_000.0,
    n_a0: float = 50.0,
    n_b0: float = 50.0,
    max_iter: int = 200,
    damping: float = 0.5,
) -> tuple[float, float, int]:
    """
    로지스틱 참여 반응함수로 양면시장 고정점 균형 (n_A*, n_B*)을 탐색합니다.
    - 각 집단 참여율 = 1 / (1 + exp(-U / scale))
    """
    n_a, n_b = n_a0, n_b0
    for step in range(1, max_iter + 1):
        u_a = v_a + alpha_a * n_b - p_a
        u_b = v_b + alpha_b * n_a - p_b

        target_a = cap_a / (1.0 + math.exp(-max(-30.0, min(30.0, u_a / scale_a))))
        target_b = cap_b / (1.0 + math.exp(-max(-30.0, min(30.0, u_b / scale_b))))

        next_a = (1.0 - damping) * n_a + damping * target_a
        next_b = (1.0 - damping) * n_b + damping * target_b

        if abs(next_a - n_a) < 1e-6 and abs(next_b - n_b) < 1e-6:
            return next_a, next_b, step
        n_a, n_b = next_a, next_b
    return n_a, n_b, max_iter


def demo_price_structure() -> None:
    """예제 1. 총가격 20,000원 고정 시 가격 구조(Price Structure)와 교차 보조 효과"""
    print("=" * 72)
    print("예제 1. 가격 구조(Price Structure) 시뮬레이션 — 총가격 20,000원 고정")
    print("=" * 72)
    total_price = 20_000.0
    cost_a, cost_b = 500.0, 2_000.0  # 인당/기업당 한계 운영비

    print(
        f"{'구분':<14} {'p_A(회원)':>10} {'p_B(기업)':>10} "
        f"{'n_A(명)':>8} {'n_B(곳)':>8} {'상호작용지수':>12} {'플랫폼이익(원)':>14}"
    )
    print("-" * 72)
    splits = [
        ("A 무료(교차보조)", 0.0),
        ("A 저가", 5_000.0),
        ("균등 배분", 10_000.0),
        ("B 저가", 15_000.0),
        ("B 무료(역배분)", 20_000.0),
    ]
    for label, p_a in splits:
        p_b = total_price - p_a
        n_a, n_b, _ = solve_equilibrium(p_a, p_b)
        interaction = n_a * n_b
        profit = p_a * n_a + p_b * n_b - (cost_a * n_a + cost_b * n_b)
        print(
            f"{label:<14} {p_a:>10,.0f} {p_b:>10,.0f} "
            f"{n_a:>8.1f} {n_b:>8.1f} {interaction:>12,.0f} {profit:>14,.0f}"
        )


def demo_negative_cross_effect() -> None:
    """예제 2. 부정적 교차 네트워크 효과 (광고 플랫폼: 시청자 alpha_A < 0)"""
    print("\n" + "=" * 72)
    print("예제 2. 비대칭·부정적 교차 네트워크 효과 (광고 플랫폼: alpha_A = -120)")
    print("=" * 72)
    print(
        f"{'광고단가 p_B':>12} {'시청자 n_A':>10} {'광고주 n_B':>10} "
        f"{'광고수익(원)':>14} {'비고'}"
    )
    print("-" * 72)
    for p_b in [2_000, 6_000, 10_000, 14_000, 18_000, 22_000, 26_000]:
        # 시청자는 무료(p_A=0), 광고주가 늘면 피로도 발생(alpha_A = -120)
        n_a, n_b, _ = solve_equilibrium(
            0.0,
            float(p_b),
            v_a=8_000.0,
            v_b=0.0,
            alpha_a=-120.0,
            alpha_b=260.0,
            scale_a=2_500.0,
            scale_b=4_000.0,
        )
        revenue = p_b * n_b
        note = ""
        if p_b == 2_000:
            note = "광고 과밀 -> 시청자 이탈"
        elif p_b == 18_000:
            note = "최적 균형 부근 (역U자 정점)"
        elif p_b == 26_000:
            note = "단가 과다 -> 광고주 이탈"
        print(f"{p_b:>12,.0f} {n_a:>10.1f} {n_b:>10.1f} {revenue:>14,.0f}   {note}")


def demo_chicken_and_egg() -> None:
    """예제 3. 닭과 달걀 문제(Chicken-and-Egg)와 임계 질량(Critical Mass)"""
    print("\n" + "=" * 72)
    print("예제 3. 닭과 달걀 문제 — 초기 시드 규모별 20라운드 성장/붕괴 동학")
    print("=" * 72)
    # 기본 효용이 음수(가입 마찰 비용 존재)이므로 상대 집단이 일정 규모 이상이어야 자생 성장
    v_a, v_b = -6_000.0, -7_000.0
    alpha_a, alpha_b = 200.0, 220.0
    scale_a, scale_b = 1_500.0, 1_500.0
    p_a, p_b = 0.0, 2_000.0

    print(f"{'초기 시드 (n_A0, n_B0)':<24} {'5라운드':>14} {'10라운드':>14} {'20라운드(최종)':>16} {'결과'}")
    print("-" * 72)
    for seed_a, seed_b in [(5, 5), (20, 20), (35, 35), (45, 45), (60, 60)]:
        n_a, n_b = float(seed_a), float(seed_b)
        snap = {}
        for r in range(1, 21):
            u_a = v_a + alpha_a * n_b - p_a
            u_b = v_b + alpha_b * n_a - p_b
            n_a = 100.0 / (1.0 + math.exp(-max(-30.0, min(30.0, u_a / scale_a))))
            n_b = 100.0 / (1.0 + math.exp(-max(-30.0, min(30.0, u_b / scale_b))))
            if r in (5, 10, 20):
                snap[r] = (n_a, n_b)
        status = "자생 성장 (이륙)" if snap[20][0] > 50 else "시장 붕괴 (실패)"
        print(
            f"({seed_a:>2}명, {seed_b:>2}곳)           "
            f"({snap[5][0]:>4.1f}, {snap[5][1]:>4.1f})   "
            f"({snap[10][0]:>4.1f}, {snap[10][1]:>4.1f})   "
            f"({snap[20][0]:>5.1f}, {snap[20][1]:>5.1f})   {status}"
        )


def demo_agent_multihoming() -> None:
    """예제 4. 멀티호밍과 Agent 시대 전환 비용 하락에 따른 플랫폼 마진 압박"""
    print("\n" + "=" * 72)
    print("예제 4. Agent 시대 전환 비용 하락 -> 멀티호밍 확대 시 플랫폼 최적 수수료")
    print("=" * 72)
    # 전환 비용이 낮아질수록(Agent가 여러 플랫폼을 실시간 비교) 기업/공급자 가격 민감도 상승(scale_b 축소)
    # 및 단일 플랫폼 독점 효과(alpha_b) 약화
    scenarios = [
        ("기존 독점 플랫폼 (높은 전환비용)", 240.0, 12_000.0),
        ("멀티호밍 확산 (중간 전환비용)", 190.0, 7_500.0),
        ("Personal Agent 매개 (낮은 전환비용)", 140.0, 4_000.0),
    ]
    print(f"{'시장 구조':<34} {'최적 p_B(원)':>12} {'참여 n_B(곳)':>12} {'최대 순이익(원)':>14}")
    print("-" * 72)
    for name, alpha_b, scale_b in scenarios:
        best_p, best_nb, best_profit = 0.0, 0.0, -1e18
        for p_b in range(2_000, 40_001, 500):
            n_a, n_b, _ = solve_equilibrium(
                0.0, float(p_b), alpha_b=alpha_b, scale_b=scale_b
            )
            profit = p_b * n_b - (500.0 * n_a + 2_000.0 * n_b)
            if profit > best_profit:
                best_p, best_nb, best_profit = float(p_b), n_b, profit
        print(f"{name:<34} {best_p:>12,.0f} {best_nb:>12.1f} {best_profit:>14,.0f}")


def demo_crisis_early_warning() -> None:
    """예제 5. KPI 변곡점 조기 감지 — 하방 CUSUM(선행 매칭률) vs 후행 GMV 경보"""
    print("\n" + "=" * 72)
    print("예제 5. 양면시장 위기·변곡점 조기 감지 (하방 CUSUM vs 후행 GMV)")
    print("=" * 72)
    rng = random.Random(42)

    # 30주 시뮬레이션: 1~12주 안정기, 13주차부터 경쟁 Agent/멀티호밍으로 공급 이탈 시작
    mu0 = 78.0       # 정상기 매칭률 평균 (%)
    sigma0 = 1.2     # 정상기 매칭률 표준편차 (%p)
    k_slack = 0.6    # CUSUM 허용 오차 (0.5 * sigma0)
    h_thresh = 5.0   # CUSUM 경보 임계값 (~4 * sigma0)

    fill_rates: list[float] = []
    n_a_series: list[float] = [80.0, 80.0]
    gmv_series: list[float] = [100.0, 100.0]
    cusum_series: list[float] = []

    s_minus = 0.0
    cusum_alert_week: int | None = None
    gmv_alert_week: int | None = None

    print(
        f"{'주차':>4} {'매칭률(%)':>10} {'CUSUM S-':>10} "
        f"{'구매자 n_A':>10} {'GMV지수':>10} {'상태 / 경보'}"
    )
    print("-" * 72)

    for week in range(1, 29):
        # 13주차부터 구조적 드리프트 시작 (매주 -0.9%p 누적 하락)
        drift = 0.0 if week < 13 else -0.9 * (week - 12)
        fill = max(30.0, mu0 + drift + rng.gauss(0.0, sigma0))
        fill_rates.append(fill)

        # 하방 CUSUM 업데이트: S_t^- = max(0, S_{t-1}^- + (mu0 - k) - x_t)
        s_minus = max(0.0, s_minus + (mu0 - k_slack) - fill)
        cusum_series.append(s_minus)

        # 시차 연쇄 동학 (VAR 유사 구조): 2주 전 매칭률 저하가 구매자 이탈로 전이
        lag_fill = fill_rates[-3] if len(fill_rates) >= 3 else mu0
        prev_na = n_a_series[-1]
        next_na = max(20.0, 0.70 * prev_na + 0.30 * (80.0 + 1.8 * (lag_fill - mu0)))
        n_a_series.append(next_na)

        # GMV는 구매자 규모와 매칭률의 곱에 다시 2주 시차로 반응 (후행 지표)
        lag_na = n_a_series[-3]
        gmv = 100.0 * (lag_na / 80.0) * (lag_fill / mu0)
        gmv_series.append(gmv)

        note = ""
        if week == 13:
            note = "<-- 실제 변곡점 시작 (경쟁/멀티호밍)"
        if cusum_alert_week is None and s_minus >= h_thresh:
            cusum_alert_week = week
            note = "[!] CUSUM 조기 경보 발동"
        if gmv_alert_week is None and gmv <= 90.0:
            gmv_alert_week = week
            note = "[X] 후행 GMV -10% 경보 (늦음)"

        if week in (1, 6, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28) or note:
            print(
                f"{week:>3}주 {fill:>10.1f} {s_minus:>10.2f} "
                f"{next_na:>10.1f} {gmv:>10.1f}   {note}"
            )

    print("-" * 72)
    if cusum_alert_week and gmv_alert_week:
        lead = gmv_alert_week - cusum_alert_week
        print(
            f"요약: 실제 변곡점(13주) -> CUSUM 조기경보({cusum_alert_week}주) "
            f"vs 후행 GMV -10%({gmv_alert_week}주) => {lead}주 골든타임 확보!"
        )


if __name__ == "__main__":
    demo_price_structure()
    demo_negative_cross_effect()
    demo_chicken_and_egg()
    demo_agent_multihoming()
    demo_crisis_early_warning()
