"""
03. 누수 없는 ML Pipeline + Stratified K-Fold + PR-AUC + Permutation Importance
- 필요 패키지: numpy, scikit-learn (선택: shap)
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    # 불균형 이진 분류 데이터 (양성 5%)
    X, y = make_classification(
        n_samples=2000,
        n_features=6,
        n_informative=3,
        n_redundant=1,
        weights=[0.95, 0.05],
        random_state=42,
    )
    feature_names = [f"feat_{i}" for i in range(X.shape[1])]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 전처리 + 모델을 하나의 Pipeline으로 묶어 CV 폴드 내부 누수 원천 차단
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(max_depth=4, random_state=42)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision"]
    )
    print("=== 1. 5-Fold Stratified CV 결과 ===")
    print(f"  CV ROC-AUC : {scores['test_roc_auc'].mean():.4f}")
    print(f"  CV PR-AUC  : {scores['test_average_precision'].mean():.4f}")

    # 최종 Test 평가
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    print("\n=== 2. Hold-out Test 평가 ===")
    print(f"  Test ROC-AUC : {roc_auc_score(y_test, probs):.4f}")
    print(f"  Test PR-AUC  : {average_precision_score(y_test, probs):.4f}")

    # 검증 데이터 기준 Permutation Importance
    perm = permutation_importance(
        pipe, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=42
    )
    print("\n=== 3. Permutation Importance (PR-AUC 하락폭) ===")
    for idx in np.argsort(perm.importances_mean)[::-1]:
        print(f"  {feature_names[idx]}: {perm.importances_mean[idx]:+.4f}")


if __name__ == "__main__":
    main()
