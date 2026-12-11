---
title: 03. 누수 없는 ML 파이프라인 · PR-AUC · Permutation Importance 예제
category: 실행 결과 해설 예제
parent: "../README.md"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 머신러닝, Pipeline, PR-AUC, PermutationImportance, 불균형데이터]
---

# 03. 누수 없는 ML 파이프라인 · PR-AUC · Permutation Importance 예제

> **상위 목차:** [02-examples/README.md](../README.md) · **실행 스크립트:** [`03_ml_pipeline_and_shap.py`](03_ml_pipeline_and_shap.py)
>
> **대응 노트:** [로지스틱 회귀와 분류 평가지표](../../01-concepts/07-machine_learning/02-로지스틱_회귀와_분류_평가지표.md) · [교차검증과 데이터 누수](../../01-concepts/07-machine_learning/04-교차검증_하이퍼파라미터_데이터누수.md) · [SHAP과 실전 ML 워크플로우](../../01-concepts/07-machine_learning/06-모델_해석_SHAP과_실전_ML_워크플로우.md)

---

## 예제 1. 불균형 데이터(양성 5%)에서의 ROC-AUC vs PR-AUC

**설정:** `2,000건` 이진 분류 데이터(양성 비율 `5%`, 유효 피처 3개 + 중복 1개 + 노이즈 2개)에 대해 `StandardScaler → HistGradientBoostingClassifier(max_depth=4)`를 하나의 `Pipeline`으로 묶어 5-Fold Stratified CV와 Hold-out Test(20%)로 평가했다.

| 평가 단계 | ROC-AUC | **PR-AUC (Average Precision)** | 해석 |
|---|---|---|---|
| **5-Fold Stratified CV** | `0.9657` | `0.8764` | 폴드 내부에서만 스케일러 fit → 누수 차단 |
| **Hold-out Test (20%)** | `0.9484` *(−0.017)* | **`0.8181`** *(−0.058)* | **양성 5% 환경에서는 PR-AUC가 성능 하락을 훨씬 민감하게 포착** |

```mermaid
xychart-beta
    title "CV(막대) vs Hold-out Test(선): ROC-AUC와 PR-AUC 비교"
    x-axis ["ROC-AUC", "PR-AUC"]
    y-axis "점수" 0.70 --> 1.00
    bar [0.9657, 0.8764]
    line [0.9484, 0.8181]
```

- **핵심 교훈:**
  1. 전처리를 `Pipeline` 밖에 두고 전체 데이터로 먼저 `fit_transform`하면 검증 폴드의 분포가 학습에 새어 들어가는 **데이터 누수**(Data Leakage)가 발생한다.
  2. 양성이 5%뿐인 불균형 문제에서는 음성(95%)을 잘 맞추는 것만으로 ROC-AUC가 `0.95` 가까이 높게 유지된다. 실무에서 사기 탐지·이탈 예측을 평가할 때는 **PR-AUC**를 반드시 함께 봐야 한다.

---

## 예제 2. Permutation Importance — 검증셋 기준 진짜 기여 피처 판별

**설정:** Hold-out Test셋에서 각 피처의 값을 무작위로 10회 섞었을 때 **PR-AUC가 얼마나 떨어지는지** 측정했다.

| 순위 | 피처 | PR-AUC 하락폭 (중요도) | 해석 |
|---|---|---|---|
| 1 | **`feat_5`** | **`+0.6431`** | 핵심 예측 피처 (섞으면 성능이 급락) |
| 2 | **`feat_4`** | **`+0.2835`** | 2번째 핵심 피처 |
| 3 | `feat_1` | `+0.0965` | 보조 기여 피처 |
| 4 | `feat_2` | `+0.0310` | 약한 기여 |
| 5 | `feat_0` | `+0.0053` | 사실상 기여 없음 (노이즈 후보) |
| 6 | **`feat_3`** | **`-0.0221`** | **음수 중요도 = 오히려 테스트 성능을 깎는 노이즈 피처 (제거 후보)** |

```mermaid
xychart-beta
    title "Permutation Importance (피처를 섞었을 때 PR-AUC 하락폭)"
    x-axis ["feat_5", "feat_4", "feat_1", "feat_2", "feat_0", "feat_3"]
    y-axis "PR-AUC 하락폭" -0.05 --> 0.70
    bar [0.6431, 0.2835, 0.0965, 0.0310, 0.0053, -0.0221]
```

- **핵심 교훈:** 트리 내부의 분할 횟수(MDI) 중요도는 학습 데이터 기준이라 노이즈 피처도 양수로 과대평가한다. 반면 검증셋 기준 **Permutation Importance**는 `feat_3`처럼 음수가 나오는 피처를 바로 잡아내어 **피처 제거(Feature Selection) 근거**로 쓸 수 있다.

---

### 직접 실행해보기
```bash
python3 notes/02-examples/03-ml_pipeline_shap/03_ml_pipeline_and_shap.py
```
