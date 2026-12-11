"""
사례 04 실행 스크립트: KGE·GNN 파라미터 메모리 규모 추정 & 스코어 함수 연산 속도 실측
- 표준 라이브러리만 사용
"""
import math
import random
import time


def estimate_memory_mb(num_params: int, bytes_per_float: int = 4) -> float:
    return (num_params * bytes_per_float) / (1024 * 1024)


def benchmark_scoring(d: int = 64, trials: int = 20_000):
    rng = random.Random(42)
    h_re = [rng.gauss(0, 1) for _ in range(d)]
    h_im = [rng.gauss(0, 1) for _ in range(d)]
    r_re = [rng.gauss(0, 1) for _ in range(d)]
    r_im = [rng.gauss(0, 1) for _ in range(d)]
    t_re = [rng.gauss(0, 1) for _ in range(d)]
    t_im = [rng.gauss(0, 1) for _ in range(d)]
    # RotatE 단위 원 위 회전 벡터 (|r| = 1)
    thetas = [rng.uniform(-math.pi, math.pi) for _ in range(d)]
    rot_re = [math.cos(th) for th in thetas]
    rot_im = [math.sin(th) for th in thetas]

    def run(fn):
        t0 = time.perf_counter()
        acc = 0.0
        for _ in range(trials):
            acc += fn()
        return (time.perf_counter() - t0) * 1000, acc

    t_transe, _ = run(lambda: -sum(abs(h + r - t) for h, r, t in zip(h_re, r_re, t_re)))
    t_distmult, _ = run(lambda: sum(h * r * t for h, r, t in zip(h_re, r_re, t_re)))
    t_complex, _ = run(
        lambda: sum(
            hr * rr * tr + hr * ri * ti + hi * rr * ti - hi * ri * tr
            for hr, hi, rr, ri, tr, ti in zip(h_re, h_im, r_re, r_im, t_re, t_im)
        )
    )
    t_rotate, _ = run(
        lambda: -sum(
            math.hypot(hr * cr - hi * ci - tr, hr * ci + hi * cr - ti)
            for hr, hi, cr, ci, tr, ti in zip(h_re, h_im, rot_re, rot_im, t_re, t_im)
        )
    )
    return {
        "TransE (실수)": t_transe,
        "DistMult (실수)": t_distmult,
        "ComplEx (복소수)": t_complex,
        "RotatE (복소수)": t_rotate,
    }


if __name__ == "__main__":
    N, R, d = 100_000, 200, 256
    print(f"=== 1. 파라미터 & float32 메모리 추정 (노드 N={N:,}, 관계 R={R}, 차원 d={d}) ===")
    specs = [
        ("TransE / DistMult (임베딩 테이블)", (N + R) * d),
        ("ComplEx / RotatE (복소수 -> 2배)", 2 * (N + R) * d),
        ("GCN 2층 가중치 (임베딩 제외)", 2 * d * d),
        ("GraphSAGE 2층 가중치 (CONCAT)", 2 * (2 * d * d)),
        ("R-GCN 2층 가중치 (기저분해 미적용)", 2 * (R + 1) * d * d),
    ]
    for name, params in specs:
        print(f"  {name:<36} | {params:>12,}개 | {estimate_memory_mb(params):7.2f} MB")

    print("\n=== 2. 스코어 함수 20,000회 연산 속도 비교 (차원 d=64, 순수 Python) ===")
    timings = benchmark_scoring(d=64, trials=20_000)
    base = timings["TransE (실수)"]
    for name, ms in timings.items():
        print(f"  {name:<18} | {ms:6.1f} ms (TransE 대비 {ms / base:.2f}x)")
