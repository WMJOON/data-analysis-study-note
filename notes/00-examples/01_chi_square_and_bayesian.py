"""
01. 카이제곱 검정(2x2, SRM) + 베이즈 Beta-Binomial A/B + 톰슨 샘플링 미니 실습
- 외부 패키지 없이 Python 표준 라이브러리(math, random)만으로 실행 가능
"""
import math
import random


def chi2_2x2(a_succ: int, a_fail: int, b_succ: int, b_fail: int) -> tuple[float, float]:
    """2x2 분할표 카이제곱 독립성 검정 (df=1, Yates 보정 없음)"""
    r1, r2 = a_succ + a_fail, b_succ + b_fail
    c1, c2 = a_succ + b_succ, a_fail + b_fail
    total = r1 + r2
    cells = [
        (a_succ, r1 * c1 / total),
        (a_fail, r1 * c2 / total),
        (b_succ, r2 * c1 / total),
        (b_fail, r2 * c2 / total),
    ]
    chi2 = sum((o - e) ** 2 / e for o, e in cells)
    p_value = math.erfc(math.sqrt(chi2 / 2.0))  # df=1 정확 p-value
    return chi2, p_value


def chi2_srm(obs_a: int, obs_b: int, ratio_a: float = 0.5) -> tuple[float, float]:
    """A/B 테스트 트래픽 배분(SRM) 적합도 검정"""
    total = obs_a + obs_b
    exp_a, exp_b = total * ratio_a, total * (1.0 - ratio_a)
    chi2 = (obs_a - exp_a) ** 2 / exp_a + (obs_b - exp_b) ** 2 / exp_b
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p_value


def bayesian_ab_mc(
    a_succ: int, a_fail: int, b_succ: int, b_fail: int, draws: int = 50_000, seed: int = 42
) -> tuple[float, float]:
    """Beta(1,1) 사전분포 기반 몬테카를로 A/B 승리 확률 및 기대 손실 계산"""
    rng = random.Random(seed)
    wins_b = 0
    loss_choose_b = 0.0
    for _ in range(draws):
        theta_a = rng.betavariate(1 + a_succ, 1 + a_fail)
        theta_b = rng.betavariate(1 + b_succ, 1 + b_fail)
        if theta_b > theta_a:
            wins_b += 1
        else:
            loss_choose_b += theta_a - theta_b
    return wins_b / draws, loss_choose_b / draws


def thompson_sampling_demo(true_rates=(0.10, 0.14, 0.08), rounds: int = 1000, seed: int = 42):
    """3개 배너(A/B/C)에 대한 톰슨 샘플링 시뮬레이션"""
    rng = random.Random(seed)
    alpha = [1] * len(true_rates)
    beta = [1] * len(true_rates)
    pulls = [0] * len(true_rates)
    for _ in range(rounds):
        samples = [rng.betavariate(a, b) for a, b in zip(alpha, beta)]
        arm = max(range(len(samples)), key=lambda i: samples[i])
        pulls[arm] += 1
        if rng.random() < true_rates[arm]:
            alpha[arm] += 1
        else:
            beta[arm] += 1
    return pulls, [a / (a + b) for a, b in zip(alpha, beta)]


if __name__ == "__main__":
    print("=== 1. 카이제곱 독립성 검정 (Track 3-04 예제) ===")
    for scale in (1, 2):
        chi2, p = chi2_2x2(50 * scale, 450 * scale, 70 * scale, 430 * scale)
        print(f"그룹당 {500 * scale:4d}명 (10% vs 14%) -> chi2={chi2:.3f}, p={p:.4f}")

    print("\n=== 2. SRM 적합도 검정 (50:50 배분 점검) ===")
    for a, b in [(530, 470), (550, 450)]:
        chi2, p = chi2_srm(a, b)
        print(f"배정 ({a}, {b}) -> chi2={chi2:.3f}, p={p:.4f}")

    print("\n=== 3. 베이즈 Beta-Binomial A/B 테스트 (Track 4-03 예제) ===")
    prob_b, exp_loss = bayesian_ab_mc(50, 450, 70, 430)
    print(f"A(50/500) vs B(70/500) -> P(B > A)={prob_b*100:.1f}%, Expected Loss(B)={exp_loss*100:.3f}%p")

    print("\n=== 4. 톰슨 샘플링 밴딧 (1,000회 노출, 진짜 전환율 A=10%, B=14%, C=8%) ===")
    pulls, est = thompson_sampling_demo()
    for name, n, r in zip(["A", "B", "C"], pulls, est):
        print(f"  {name}안: 노출 {n:4d}회, 사후 평균 전환율={r*100:.1f}%")
