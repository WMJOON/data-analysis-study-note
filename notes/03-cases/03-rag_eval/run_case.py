"""
사례 03 실행 스크립트: 랭킹(NDCG@4) + LLM 심판 Cohen's Kappa + McNemar 검정 + Paired Bootstrap
- 표준 라이브러리만 사용
"""
import math
import random


def ndcg_at_k(rels: list[int], k: int) -> float:
    dcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = sorted(rels, reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def cohens_kappa(tp: int, tn: int, fp: int, fn: int) -> float:
    n = tp + tn + fp + fn
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    return (po - pe) / (1.0 - pe)


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) * (0.5**n) for i in range(k + 1)))


def paired_bootstrap_ci(a: list[int], b: list[int], n_boot: int = 10_000, seed: int = 42):
    rng = random.Random(seed)
    n = len(a)
    diffs = [y - x for x, y in zip(a, b)]
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(diffs) / n, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


if __name__ == "__main__":
    print("=== [1] 리트리버 순위 품질 (NDCG@4) ===")
    print(f"  모델 A [1,0,1,0]: NDCG@4 = {ndcg_at_k([1,0,1,0], 4):.3f}")
    print(f"  모델 B [0,0,1,1]: NDCG@4 = {ndcg_at_k([0,0,1,1], 4):.3f}")

    print("\n=== [2] LLM 심판 신뢰도 (Cohen's Kappa) ===")
    print(f"  깡통 심판(전부 Pass): kappa = {cohens_kappa(90, 0, 10, 0):.3f}")
    print(f"  실무 심판(TP88/TN7) : kappa = {cohens_kappa(88, 7, 3, 2):.3f} (>=0.70 통과)")

    print("\n=== [3] 프롬프트 A(78%) vs B(86%) 대응표본 검정 ===")
    print(f"  McNemar 정확 이항 p-value (b=2, c=10): p = {mcnemar_exact_p(2, 10):.4f}")
    sa = [1]*76 + [1]*2 + [0]*10 + [0]*12
    sb = [1]*76 + [0]*2 + [1]*10 + [0]*12
    diff, lo, hi = paired_bootstrap_ci(sa, sb)
    print(f"  Paired Bootstrap 95% CI: {diff*100:+.1f}%p [{lo*100:+.1f}%p, {hi*100:+.1f}%p]")
