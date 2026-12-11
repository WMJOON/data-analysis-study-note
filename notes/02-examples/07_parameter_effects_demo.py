"""
07. 핵심 파라미터 변화 체감 실습 (표준 라이브러리 즉시 실행 + scikit-learn 있으면 트리 깊이 실험 추가)
- [1] Ridge 정규화 alpha (0.01 -> 1.0 -> 100.0): 계수 수축과 Test 오차 변화
- [2] 베이즈 사전 강도 (alpha + beta): 소표본 노이즈 억제 vs 새 데이터 수렴 속도
- [3] PageRank 감쇠 계수 (d = 0.50 -> 0.85 -> 0.95): 허브 집중도 변화
- [4] (선택: scikit-learn) 트리 max_depth (2 -> 5 -> 12): Train vs Test AUC 과적합 체감
"""
import math
import random


def demo_ridge_alpha():
    """단순 1변수 + 노이즈 데이터에서 Ridge alpha에 따른 기울기(b) 수축과 Train/Test MSE 비교"""
    rng = random.Random(42)
    # 진짜 관계: y = 2.0 * x + noise
    train = [(x, 2.0 * x + rng.gauss(0, 3.0)) for x in [rng.uniform(-2, 2) for _ in range(12)]]
    test = [(x, 2.0 * x + rng.gauss(0, 3.0)) for x in [rng.uniform(-2, 2) for _ in range(200)]]
    s_xx = sum(x * x for x, _ in train)
    s_xy = sum(x * y for x, y in train)

    print("=== [1] Ridge 정규화 alpha (진짜 기울기=2.0, 소표본 n=12) ===")
    for alpha in [0.0, 1.0, 10.0, 100.0]:
        b = s_xy / (s_xx + alpha)
        tr_mse = sum((y - b * x) ** 2 for x, y in train) / len(train)
        te_mse = sum((y - b * x) ** 2 for x, y in test) / len(test)
        print(f"  alpha={alpha:5.1f} | 추정 기울기 b={b:5.2f} | Train MSE={tr_mse:5.2f} | Test MSE={te_mse:5.2f}")


def demo_bayesian_prior_strength():
    """사전 강도(alpha+beta)에 따라 1/2 클릭과 20/100 클릭 관측 시 사후 평균이 어떻게 다른지 비교"""
    print("\n=== [2] 베이즈 사전 강도 (사전 평균 10% 고정, 강도만 다르게) ===")
    priors = [("약한 사전 Beta(1,9) [n=10]", 1, 9), ("중간 사전 Beta(5,45) [n=50]", 5, 45), ("강한 사전 Beta(50,450) [n=500]", 50, 450)]
    for label, a, b in priors:
        p_small = (a + 1) / (a + b + 2)       # 극초기 1/2 (50%) 관측
        p_large = (a + 20) / (a + b + 100)    # 20/100 (20%) 관측
        print(f"  {label:<32} | 1/2 관측 후={p_small*100:4.1f}% | 20/100 관측 후={p_large*100:4.1f}%")


def demo_pagerank_damping():
    """방향 그래프(A,B,C,D -> Hub -> Leaf)에서 감쇠 계수 d에 따른 Hub 점수 집중도 변화"""
    nodes = ["A", "B", "C", "D", "Hub", "Leaf"]
    out_links = {"A": ["Hub"], "B": ["Hub"], "C": ["Hub"], "D": ["Hub"], "Hub": ["Leaf"], "Leaf": ["A"]}
    n = len(nodes)
    print("\n=== [3] PageRank 감쇠 계수 alpha(d)에 따른 Hub 점수 집중도 ===")
    for d in [0.50, 0.85, 0.95]:
        pr = {u: 1.0 / n for u in nodes}
        for _ in range(50):
            nxt = {u: (1.0 - d) / n for u in nodes}
            for u, targets in out_links.items():
                for v in targets:
                    nxt[v] += d * pr[u] / len(targets)
            pr = nxt
        print(f"  d={d:.2f} | Hub={pr['Hub']:.3f} | Leaf={pr['Leaf']:.3f} | 일반노드(B)={pr['B']:.3f}")


def demo_tree_max_depth():
    """scikit-learn 설치 시: max_depth에 따른 Train vs Test AUC 과적합 체감"""
    try:
        from sklearn.datasets import make_classification
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        print("\n=== [4] 트리 max_depth 실험 (scikit-learn 설치 시 자동 실행) ===")
        print("  pip install scikit-learn 후 실행하면 max_depth별 Train/Test AUC 과적합이 출력됩니다.")
        return

    X, y = make_classification(n_samples=1000, n_features=12, n_informative=4, flip_y=0.1, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    print("\n=== [4] DecisionTree max_depth에 따른 Train vs Test AUC (과적합 체감) ===")
    for depth in [2, 4, 8, 15]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_tr, y_tr)
        tr_auc = roc_auc_score(y_tr, clf.predict_proba(X_tr)[:, 1])
        te_auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])
        print(f"  max_depth={depth:2d} | Train AUC={tr_auc:.3f} | Test AUC={te_auc:.3f} | 격차={tr_auc - te_auc:+.3f}")


if __name__ == "__main__":
    demo_ridge_alpha()
    demo_bayesian_prior_strength()
    demo_pagerank_damping()
    demo_tree_max_depth()
