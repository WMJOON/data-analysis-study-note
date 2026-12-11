"""
06. LLM·에이전트 평가 통계학 실습: McNemar's Test + Paired Bootstrap 95% CI + Cohen's Kappa
- 외부 패키지 없이 Python 표준 라이브러리만으로 실행 가능
"""
import math
import random


def mcnemar_test(b: int, c: int) -> tuple[float, float, float]:
    """
    대응표본 정오답 비교 (b: A만 정답, c: B만 정답)
    반환: (chi2, chi2_p, exact_binomial_p)
    """
    n = b + c
    chi2 = (b - c) ** 2 / n if n > 0 else 0.0
    chi2_p = math.erfc(math.sqrt(chi2 / 2.0))
    # 소표본(b+c < 25) 정석: 양측 정확 이항검정
    k = min(b, c)
    exact_p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5**n) for i in range(k + 1)))
    return chi2, chi2_p, exact_p


def paired_bootstrap_ci(
    scores_a: list[float], scores_b: list[float], n_boot: int = 10_000, seed: int = 42
) -> tuple[float, float, float]:
    """동일 문항 쌍에 대한 (B - A) 평균 차이의 95% 부트스트랩 신뢰구간"""
    rng = random.Random(seed)
    n = len(scores_a)
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    obs_diff = sum(diffs) / n
    boot_means = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[int(0.975 * n_boot)]
    return obs_diff, lo, hi


def cohens_kappa(tp: int, tn: int, fp: int, fn: int) -> tuple[float, float, float]:
    """사람 vs LLM 심판 이진 채점 일치도 (po, pe, kappa)"""
    total = tp + tn + fp + fn
    po = (tp + tn) / total
    p_h_pos = (tp + fn) / total
    p_l_pos = (tp + fp) / total
    p_h_neg = (tn + fp) / total
    p_l_neg = (tn + fn) / total
    pe = p_h_pos * p_l_pos + p_h_neg * p_l_neg
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 0.0
    return po, pe, kappa


if __name__ == "__main__":
    print("=== 1. 맥니마 검정 (100문항: 둘 다 정답 76, A만 2, B만 10, 둘 다 오답 12) ===")
    chi2, chi2_p, exact_p = mcnemar_test(b=2, c=10)
    print(f"  chi2={chi2:.3f}, chi2_p={chi2_p:.4f}, exact_binomial_p={exact_p:.4f}")

    print("\n=== 2. 페어드 부트스트랩 95% CI (동일 100문항) ===")
    scores_a = [1.0] * 76 + [1.0] * 2 + [0.0] * 10 + [0.0] * 12
    scores_b = [1.0] * 76 + [0.0] * 2 + [1.0] * 10 + [0.0] * 12
    diff, lo, hi = paired_bootstrap_ci(scores_a, scores_b)
    print(f"  차이(B - A) = {diff*100:+.1f}%p, 95% CI = [{lo*100:+.1f}%p, {hi*100:+.1f}%p]")

    print("\n=== 3. Cohen's Kappa (사람 Pass 90%, Fail 10% 기준) ===")
    for name, counts in [
        ("깡통 심판(전부 Pass)", (90, 0, 10, 0)),
        ("실무 심판(TP88/TN7)", (88, 7, 3, 2)),
    ]:
        po, pe, k = cohens_kappa(*counts)
        print(f"  {name}: 단순일치={po*100:.1f}%, 우연일치={pe*100:.1f}%, kappa={k:.3f}")
