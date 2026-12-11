"""
02. 표준화 전/후 PCA 분산 왜곡 비교 + K-Means 실루엣 점수 실습
- 필요 패키지: numpy, scikit-learn
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def main():
    rng = np.random.default_rng(42)
    n = 300

    # 단위 차이가 큰 3개 변수 생성: 연매출(천만 원 단위), 월방문수(회), 체류분(분)
    latent = rng.normal(0, 1, size=n)
    annual_rev = 50_000_000 + latent * 15_000_000 + rng.normal(0, 3_000_000, n)
    monthly_visits = 15 + latent * 5 + rng.normal(0, 2, n)
    stay_minutes = 30 + rng.normal(0, 8, n)  # 독립적인 별도 축

    X = np.column_stack([annual_rev, monthly_visits, stay_minutes])

    print("=== 1. 표준화 없이 PCA (단위 큰 연매출이 PC1을 99.99% 독식!) ===")
    pca_raw = PCA().fit(X)
    print("설명 분산 비율:", np.round(pca_raw.explained_variance_ratio_, 6))

    print("\n=== 2. Z-score 표준화 후 PCA (정상적인 구조 포착) ===")
    X_std = StandardScaler().fit_transform(X)
    pca_std = PCA().fit(X_std)
    print("설명 분산 비율:", np.round(pca_std.explained_variance_ratio_, 4))
    print("누적 설명 분산:", np.round(np.cumsum(pca_std.explained_variance_ratio_), 4))
    print("PC1 로딩(매출, 방문, 체류):", np.round(pca_std.components_[0], 3))

    print("\n=== 3. K-Means 군집 수(K)별 WCSS & 실루엣 점수 ===")
    for k in range(2, 6):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_std)
        sil = silhouette_score(X_std, km.labels_)
        print(f"  K={k}: WCSS={km.inertia_:6.1f}, Silhouette={sil:.3f}")


if __name__ == "__main__":
    main()
