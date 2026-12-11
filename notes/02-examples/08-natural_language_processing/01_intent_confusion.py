"""
08. 자연어처리(NLP) 고객상담 6개 인텐트 — 혼동행렬 재배열(OLO · Fiedler Vector) + 조건부 엔트로피
- 필요 패키지: numpy, scipy
"""
import math
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform


def print_matrix(labels: list[str], mat: np.ndarray, title: str):
    print(f"\n[{title}]")
    header = "실제\\예측".ljust(10) + "".join(f"{lb[:4]:>7}" for lb in labels)
    print(header)
    for lb, row in zip(labels, mat):
        print(f"{lb[:4]:<10}" + "".join(f"{int(v):>7d}" for v in row))


def main():
    labels = ["결제오류", "배송지연", "송장누락", "오배송", "카드거절", "환불요청"]
    C = np.array([
        [72,  1,  0,  0, 18,  9],
        [ 0, 74, 15,  9,  0,  2],
        [ 0, 14, 76,  8,  0,  2],
        [ 1,  8, 10, 75,  0,  6],
        [20,  0,  0,  0, 71,  9],
        [10,  4,  3,  5,  8, 70],
    ], dtype=float)

    print_matrix(labels, C, "재배열 전 (가나다순 — 오분류가 사방에 흩어짐)")

    # 1. OLO (Hierarchical Clustering + Optimal Leaf Ordering)
    C_norm = C / C.sum(axis=1, keepdims=True)
    S = 0.5 * (C_norm + C_norm.T)
    np.fill_diagonal(S, 1.0)
    dist = np.clip(1.0 - S, 0.0, None)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    Z_opt = optimal_leaf_ordering(Z, condensed)
    olo_order = list(leaves_list(Z_opt))

    print_matrix([labels[i] for i in olo_order], C[np.ix_(olo_order, olo_order)], "OLO 재배열 후 (결제 3x3 · 배송 3x3 대각 블록)")

    # 2. Spectral Seriation (Fiedler Vector)
    W = 0.5 * (C + C.T)
    np.fill_diagonal(W, 0.0)
    L = np.diag(W.sum(axis=1)) - W
    _, eigvecs = np.linalg.eigh(L)
    spec_order = list(np.argsort(eigvecs[:, 1]))
    print("\nFiedler Vector 정렬 순서:", [labels[i] for i in spec_order])

    # 3. 조건부 엔트로피 H(Y | Y_hat = k)
    print("\n[조건부 엔트로피 H(Y | Y_hat = k)]")
    col_sums = C.sum(axis=0)
    entropies = []
    for k, lb in enumerate(labels):
        probs = C[:, k] / col_sums[k]
        h = -sum(p * math.log2(p) for p in probs if p > 0)
        entropies.append((h, lb, int(col_sums[k])))
    for h, lb, cnt in sorted(entropies, reverse=True):
        print(f"  예측='{lb}': H = {h:.3f} bits (총 예측 {cnt}건)")


if __name__ == "__main__":
    main()
