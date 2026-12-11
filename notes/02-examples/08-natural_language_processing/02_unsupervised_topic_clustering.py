"""
NLP 02. 라벨 없는 CS 문의 비지도 군집화 — K-Means(강제 할당) vs DBSCAN(노이즈 -1 자동 분리)
- 필요 패키지: numpy, scikit-learn
"""
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def main():
    rng = np.random.default_rng(42)
    # 3개 핵심 불만 토픽(각 60건) + 분류 불가 잡음/신규 단발 문의 20건 (라벨 -1)
    c0 = rng.normal([0.0, 0.0], 0.45, size=(60, 2))    # 결제/환불 불만
    c1 = rng.normal([4.0, 0.5], 0.50, size=(60, 2))    # 배송 지연 불만
    c2 = rng.normal([1.8, 4.2], 0.48, size=(60, 2))    # 앱 크래시/로그인 오류
    noise = rng.uniform([-3.0, -3.0], [7.0, 7.0], size=(20, 2))
    # 기존 중심과 너무 가까운 노이즈는 바깥으로 밀어 진짜 잡음 생성
    for i in range(len(noise)):
        while min(np.linalg.norm(noise[i] - c) for c in ([0, 0], [4, 0.5], [1.8, 4.2])) < 1.8:
            noise[i] = rng.uniform([-3.0, -3.0], [7.0, 7.0])

    X = np.vstack([c0, c1, c2, noise])
    y_true = np.array([0] * 60 + [1] * 60 + [2] * 60 + [-1] * 20)

    # 1. K-Means (K=3): 노이즈 20건도 강제로 3개 토픽에 편입 -> 토픽 오염
    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    km_ari = adjusted_rand_score(y_true, km.labels_)
    km_sil = silhouette_score(X, km.labels_)

    # 2. DBSCAN: 밀도 기반 군집화 -> 노이즈(-1) 자동 분리
    db = DBSCAN(eps=0.95, min_samples=8).fit(X)
    n_clusters = len(set(db.labels_) - {-1})
    n_noise = int((db.labels_ == -1).sum())
    noise_recall = ((db.labels_ == -1) & (y_true == -1)).sum() / 20.0
    db_ari = adjusted_rand_score(y_true, db.labels_)
    mask = db.labels_ != -1
    db_sil = silhouette_score(X[mask], db.labels_[mask])

    print("=== NLP 비지도 토픽 군집화 (3개 토픽 180건 + 잡음 20건) ===")
    print(f"K-Means(K=3) : 탐지 군집=3, 노이즈 분리= 0건 | ARI={km_ari:.3f}, Silhouette={km_sil:.3f}")
    print(f"DBSCAN       : 탐지 군집={n_clusters}, 노이즈 분리={n_noise:2d}건 (실제 노이즈 재현율 {noise_recall*100:.0f}%) | ARI={db_ari:.3f}, 유효군집 Silhouette={db_sil:.3f}")


if __name__ == "__main__":
    main()
