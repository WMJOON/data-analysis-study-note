"""
17. 서비스 자원 배분(Service Resource Allocation) · 경영과학(OR) 시뮬레이션 예제 (표준 라이브러리 전용)

Product 중심 최적화에서 Service 중심 최적화(고객 여정 전체 자원 배분)로의 전환을
5가지 시뮬레이션으로 확인합니다.

  P_success(x) = prod_{i=1..n} p_i(x_i),  subject to sum(x_i) <= B, x_i >= 0

실행:
  python3 notes/02-examples/17-service_resource_allocation/17_service_resource_allocation.py
"""
import math


# 5단계 고객 여정 체감수익 모형: p_i(x) = base + (cap - base) * (1 - exp(-k * x))
STAGES = [
    # (이름, 기본성공률 base, 상한 cap, 효율계수 k)
    ("고객 획득", 0.58, 0.86, 0.068),
    ("상품 탐색", 0.68, 0.90, 0.081),
    ("구매 전환", 0.52, 0.92, 0.065),
    ("주문 이행", 0.90, 0.95, 0.030),
    ("고객 유지", 0.50, 0.88, 0.060),
]


def stage_prob(base: float, cap: float, k: float, x: float) -> float:
    return base + (cap - base) * (1.0 - math.exp(-k * x))


def journey_prob(alloc: list[float], stages: list[tuple[str, float, float, float]] = STAGES) -> float:
    p = 1.0
    for (_, base, cap, k), x in zip(stages, alloc):
        p *= stage_prob(base, cap, k, x)
    return p


def optimize_greedy(
    budget: int,
    stages: list[tuple[str, float, float, float]] = STAGES,
    step: float = 1.0,
) -> list[float]:
    """
    로그 목적함수 sum(ln p_i(x_i))는 각 항이 오목(concave)하므로
    단위 예산당 한계 로그 효용이 최대인 단계에 투자하는 탐욕법으로 전역 최적에 수렴합니다.
    """
    alloc = [0.0] * len(stages)
    steps = int(round(budget / step))
    for _ in range(steps):
        best_idx = 0
        best_gain = -1.0
        for i, (_, base, cap, k) in enumerate(stages):
            p_now = stage_prob(base, cap, k, alloc[i])
            p_next = stage_prob(base, cap, k, alloc[i] + step)
            gain = math.log(p_next) - math.log(p_now)
            if gain > best_gain:
                best_gain = gain
                best_idx = i
        alloc[best_idx] += step
    return alloc


def demo_equal_vs_optimal() -> None:
    """예제 1. 균등 배분 vs 한계효용 최적 배분 (총 예산 B = 100단위)"""
    print("=" * 74)
    print("예제 1. 균등 배분 vs 한계효용 최적 배분 (총 예산 B = 100단위)")
    print("=" * 74)
    equal = [20.0] * len(STAGES)
    optimal = optimize_greedy(100)

    p_eq = journey_prob(equal)
    p_opt = journey_prob(optimal)
    rel_lift = (p_opt / p_eq - 1.0) * 100.0

    print(
        f"{'단계':<10} {'균등배분':>8} {'균등성공률':>10} "
        f"{'최적배분':>8} {'최적성공률':>10} {'배분변화':>10}"
    )
    print("-" * 74)
    for i, (name, base, cap, k) in enumerate(STAGES):
        pe = stage_prob(base, cap, k, equal[i]) * 100
        po = stage_prob(base, cap, k, optimal[i]) * 100
        diff = optimal[i] - equal[i]
        print(
            f"{name:<10} {equal[i]:>7.1f}  {pe:>9.1f}% "
            f"{optimal[i]:>7.1f}  {po:>9.1f}% {diff:>+9.1f}"
        )
    print("-" * 74)
    print(
        f"전체 여정 성공률: 균등 {p_eq * 100:.2f}% -> 최적 {p_opt * 100:.2f}% "
        f"(상대 개선 +{rel_lift:.2f}%, 절대 +{(p_opt - p_eq) * 100:.2f}%p)"
    )


def demo_bottleneck_marginal_return() -> None:
    """예제 2. 병목과 한계수익 — 개별 KPI 개선 vs 전체 서비스 성과 개선"""
    print("\n" + "=" * 74)
    print("예제 2. 추가 예산 +10단위 투입 시 개별 KPI vs 전체 여정 성공률 변화")
    print("=" * 74)
    # 현재 상태: 주문 이행·상품 탐색에 과투자, 구매 전환·고객 유지가 병목인 불균형 배분
    current = [20.0, 30.0, 10.0, 30.0, 10.0]
    p_base = journey_prob(current)

    print(
        f"{'투입 단계':<10} {'현재배분':>8} {'현재성공률':>10} "
        f"{'개별KPI상승':>12} {'전체성공률상승':>14} {'판정'}"
    )
    print("-" * 74)
    rows = []
    for i, (name, base, cap, k) in enumerate(STAGES):
        p_now = stage_prob(base, cap, k, current[i])
        p_after = stage_prob(base, cap, k, current[i] + 10.0)
        cand = list(current)
        cand[i] += 10.0
        j_after = journey_prob(cand)
        rows.append((name, current[i], p_now * 100, (p_after - p_now) * 100, (j_after - p_base) * 100))

    best_total = max(r[4] for r in rows)
    for name, cur_x, cur_p, d_stage, d_total in rows:
        tag = "<-- 전체 서비스 최고 효율 (병목)" if abs(d_total - best_total) < 1e-9 else ""
        print(
            f"{name:<10} {cur_x:>7.1f}  {cur_p:>9.1f}% "
            f"{d_stage:>+10.2f}%p {d_total:>+12.2f}%p   {tag}"
        )


def demo_pareto_frontier() -> None:
    """예제 3. 다목적 최적화와 파레토 프런티어 (여정 성공률 vs 순이익 vs 운영비용)"""
    print("\n" + "=" * 74)
    print("예제 3. 다목적 최적화 — 고객 성공률 · 플랫폼 순이익 · 운영 비용 파레토 분석")
    print("=" * 74)
    # 1단위 자원 = 12만원, 성공률 1%p당 기대 매출 기여 = 100만원 (총 시장 규모 1억원 가정)
    unit_cost = 12.0
    revenue_scale = 10_000.0  # 성공률 100% 기준 매출 10,000만원(1억원)

    policies = [
        ("저비용 절약형 (B=40, 최적)", optimize_greedy(40)),
        ("균형 수익형 (B=70, 최적)", optimize_greedy(70)),
        ("성장 최적화형 (B=100, 최적)", optimize_greedy(100)),
        ("고품질 과투자형 (B=150, 최적)", optimize_greedy(150)),
        ("비효율 균등형 (B=100, 균등)", [20.0] * 5),
        ("주문 집중 편향형 (B=100, 편향)", [10.0, 15.0, 10.0, 55.0, 10.0]),
    ]

    results = []
    for name, alloc in policies:
        p_suc = journey_prob(alloc) * 100.0
        cost = sum(alloc) * unit_cost
        profit = revenue_scale * (p_suc / 100.0) - cost
        results.append((name, p_suc, cost, profit))

    # 파레토 지배 판정: (성공률 높을수록, 비용 낮을수록, 이익 높을수록 좋음)
    print(f"{'정책':<30} {'성공률(%)':>10} {'비용(만원)':>11} {'순이익(만원)':>12} {'파레토 상태'}")
    print("-" * 74)
    for i, (name, s_i, c_i, pr_i) in enumerate(results):
        dominated = False
        for j, (_, s_j, c_j, pr_j) in enumerate(results):
            if i == j:
                continue
            if (s_j >= s_i and c_j <= c_i and pr_j >= pr_i) and (
                s_j > s_i or c_j < c_i or pr_j > pr_i
            ):
                dominated = True
                break
        status = "지배됨 (비효율)" if dominated else "파레토 최적 ★"
        print(f"{name:<30} {s_i:>9.2f}% {c_i:>10,.0f} {pr_i:>11,.0f}   {status}")


def demo_dynamic_allocation() -> None:
    """예제 4. 동적 자원 배분 — 분기별 환경 변화 시 고정 배분 vs 동적 재배분"""
    print("\n" + "=" * 74)
    print("예제 4. 분기별 시장 변화 대응 — 고정 배분(Static) vs 동적 재배분(Dynamic)")
    print("=" * 74)
    quarters = [
        ("Q1 평시", STAGES),
        (
            "Q2 성수기(탐색·전환 병목)",
            [
                ("고객 획득", 0.65, 0.88, 0.065),
                ("상품 탐색", 0.54, 0.90, 0.075),
                ("구매 전환", 0.44, 0.92, 0.070),
                ("주문 이행", 0.88, 0.95, 0.035),
                ("고객 유지", 0.52, 0.88, 0.060),
            ],
        ),
        (
            "Q3 경쟁 심화(획득·유지 이탈)",
            [
                ("고객 획득", 0.42, 0.84, 0.070),
                ("상품 탐색", 0.70, 0.90, 0.080),
                ("구매 전환", 0.56, 0.92, 0.065),
                ("주문 이행", 0.90, 0.95, 0.030),
                ("고객 유지", 0.36, 0.86, 0.068),
            ],
        ),
        (
            "Q4 물류 대란(주문 이행 병목)",
            [
                ("고객 획득", 0.60, 0.86, 0.068),
                ("상품 탐색", 0.68, 0.90, 0.081),
                ("구매 전환", 0.54, 0.92, 0.065),
                ("주문 이행", 0.58, 0.95, 0.085),
                ("고객 유지", 0.50, 0.88, 0.060),
            ],
        ),
    ]
    static_alloc = optimize_greedy(100, STAGES)
    static_sum, dyn_sum = 0.0, 0.0

    print(f"{'분기 시나리오':<26} {'고정배분':>10} {'동적재배분':>10} {'개선폭':>10} {'최대 투자 단계'}")
    print("-" * 74)
    for q_name, q_stages in quarters:
        dyn_alloc = optimize_greedy(100, q_stages)
        p_st = journey_prob(static_alloc, q_stages) * 100
        p_dy = journey_prob(dyn_alloc, q_stages) * 100
        static_sum += p_st
        dyn_sum += p_dy
        top_idx = max(range(len(dyn_alloc)), key=lambda idx: dyn_alloc[idx])
        top_label = f"{q_stages[top_idx][0]}({dyn_alloc[top_idx]:.0f})"
        print(f"{q_name:<26} {p_st:>9.2f}% {p_dy:>9.2f}% {p_dy - p_st:>+9.2f}%p  {top_label}")
    print("-" * 74)
    print(
        f"연간 평균 성공률: 고정 {static_sum / 4:.2f}% -> 동적 {dyn_sum / 4:.2f}% "
        f"(평균 +{(dyn_sum - static_sum) / 4:.2f}%p 개선)"
    )


def demo_agent_orchestration() -> None:
    """예제 5. Agent Orchestration — 추론 비용 · 정확도 · 지연시간 · 인간 개입 비용 최적화"""
    print("\n" + "=" * 74)
    print("예제 5. Agent Orchestration — 1,000건 요청의 3계층 라우팅 비용·정확도 최적화")
    print("=" * 74)
    # 1,000건 요청 분포: 단순 600건 / 복합 300건 / 고위험·예외 100건
    # 각 계층(경량 LLM, 고성능 LLM, 인간 상담사)의 (단가 원, 지연 초, 단순/복합/고위험 정확도)
    volumes = {"단순": 600, "복합": 300, "고위험": 100}
    # 요청 유형별 오처리 1건당 기대 손실 (단순 재문의 vs 복합 이탈 vs 고위험 배상·분쟁)
    error_penalties = {"단순": 5_000.0, "복합": 15_000.0, "고위험": 50_000.0}

    tiers = {
        "경량 LLM": {"cost": 15.0, "lat": 0.6, "acc": {"단순": 0.95, "복합": 0.68, "고위험": 0.35}},
        "고성능 LLM": {"cost": 180.0, "lat": 3.2, "acc": {"단순": 0.98, "복합": 0.93, "고위험": 0.72}},
        "인간 상담사": {"cost": 3_500.0, "lat": 45.0, "acc": {"단순": 0.99, "복합": 0.97, "고위험": 0.96}},
    }

    strategies = [
        ("단일 경량 LLM (저비용)", {"단순": "경량 LLM", "복합": "경량 LLM", "고위험": "경량 LLM"}),
        ("단일 고성능 LLM (일괄)", {"단순": "고성능 LLM", "복합": "고성능 LLM", "고위험": "고성능 LLM"}),
        ("전원 인간 상담사 (고비용)", {"단순": "인간 상담사", "복합": "인간 상담사", "고위험": "인간 상담사"}),
        ("3계층 Agent Orchestration ★", {"단순": "경량 LLM", "복합": "고성능 LLM", "고위험": "인간 상담사"}),
    ]

    print(
        f"{'운영 전략':<28} {'정확도':>8} {'평균지연':>9} "
        f"{'운영비(만원)':>11} {'오류손실(만원)':>12} {'총비용(만원)':>11}"
    )
    print("-" * 74)
    for name, routing in strategies:
        total_n = sum(volumes.values())
        op_cost = 0.0
        err_cost = 0.0
        correct = 0.0
        total_lat = 0.0
        for kind, n in volumes.items():
            t = tiers[routing[kind]]
            op_cost += n * t["cost"]
            acc = t["acc"][kind]
            correct += n * acc
            err_cost += n * (1.0 - acc) * error_penalties[kind]
            total_lat += n * t["lat"]
        tot_cost = op_cost + err_cost
        print(
            f"{name:<28} {correct / total_n * 100:>7.1f}% {total_lat / total_n:>7.1f}초 "
            f"{op_cost / 10_000:>10.1f} {err_cost / 10_000:>11.1f} {tot_cost / 10_000:>10.1f}"
        )


if __name__ == "__main__":
    demo_equal_vs_optimal()
    demo_bottleneck_marginal_return()
    demo_pareto_frontier()
    demo_dynamic_allocation()
    demo_agent_orchestration()
