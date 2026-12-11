"""
사례 01 실행 스크립트: SRM 점검 -> 심슨의 역설 확인 -> 재실험 카이제곱 -> 베이즈 A/B 기대 손실
- 표준 라이브러리만 사용
"""
import math
import random


def chi2_2x2(a1: int, a0: int, b1: int, b0: int) -> tuple[float, float]:
    r1, r2 = a1 + a0, b1 + b0
    c1, c2 = a1 + b1, a0 + b0
    n = r1 + r2
    cells = [(a1, r1 * c1 / n), (a0, r1 * c2 / n), (b1, r2 * c1 / n), (b0, r2 * c2 / n)]
    chi2 = sum((o - e) ** 2 / e for o, e in cells)
    return chi2, math.erfc(math.sqrt(chi2 / 2.0))


def bayesian_ab(a1: int, a0: int, b1: int, b0: int, draws: int = 50_000, seed: int = 42):
    rng = random.Random(seed)
    wins, loss = 0, 0.0
    for _ in range(draws):
        ta = rng.betavariate(1 + a1, 1 + a0)
        tb = rng.betavariate(1 + b1, 1 + b0)
        if tb > ta:
            wins += 1
        else:
            loss += ta - tb
    return wins / draws, loss / draws


if __name__ == "__main__":
    print("=== [Step 1~2] 1차 실험: 심슨의 역설 & 기기 배분 불균형(SRM) ===")
    a_mob, a_web = (20, 200), (240, 800)   # A: 모바일 10%, 웹 30% -> 전체 26%
    b_mob, b_web = (96, 800), (64, 200)    # B: 모바일 12%, 웹 32% -> 전체 16%
    print(f"  전체 합산: A={(a_mob[0]+a_web[0])/1000*100:.1f}% vs B={(b_mob[0]+b_web[0])/1000*100:.1f}%")
    print(f"  모바일만 : A={a_mob[0]/a_mob[1]*100:.1f}% vs B={b_mob[0]/b_mob[1]*100:.1f}% (+2.0%p)")
    print(f"  웹만     : A={a_web[0]/a_web[1]*100:.1f}% vs B={b_web[0]/b_web[1]*100:.1f}% (+2.0%p)")
    srm_chi2, srm_p = chi2_2x2(200, 800, 800, 200)
    print(f"  기기 배분 SRM 검정: chi2={srm_chi2:.1f}, p={srm_p:.2e} -> 배분 버그 확정!")

    print("\n=== [Step 3~4] 정상 재실험 (모바일 각 500명: 50 vs 70 구매) ===")
    chi2, p = chi2_2x2(50, 450, 70, 430)
    win_b, exp_loss = bayesian_ab(50, 450, 70, 430)
    print(f"  카이제곱 검정 : chi2={chi2:.3f}, p={p:.4f} (0.05 문턱 아슬아슬)")
    print(f"  베이즈 A/B    : P(B > A)={win_b*100:.1f}%, Expected Loss(B)={exp_loss*100:.3f}%p -> 배포 권장")
