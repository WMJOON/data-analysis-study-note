---
title: 02. LLM 심판과 평가자 일치도 — Cohen's Kappa · Krippendorff's Alpha
track: Track 12 (LLM · 에이전트 평가의 통계학)
order: 2
parent: "../../../docs/01-학습-로드맵.md"
prev: "[01-모델 비교와 맥니마 검정 · 부트스트랩](01-모델_비교와_맥니마_검정_부트스트랩.md)"
estimated_time: 20분
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, LLM평가, Evals, CohensKappa, KrippendorffAlpha, LLMJudge]
---

# 02. LLM 심판과 평가자 일치도 — Cohen's Kappa · Krippendorff's Alpha

> **트랙:** Track 12. LLM · 에이전트 평가의 통계학 · **소요 시간:** 약 20분 · **이전:** [01-모델 비교와 맥니마 검정 · 부트스트랩](01-모델_비교와_맥니마_검정_부트스트랩.md) · **실습 코드:** [06_eval_mcnemar_and_kappa.py](../../02-examples/06_eval_mcnemar_and_kappa.py)

---

## 2.1 문제에서 출발하기: “LLM 심판이 사람과 85% 일치한다”는 착시

사람이 100개 응답을 채점했더니 **90개 Pass, 10개 Fail**이었다.
LLM-as-a-Judge에게 채점을 맡겼더니 아무 고민 없이 **100개 전부 Pass**라고 찍었다.

- **단순 일치율(Raw Agreement):** `90%`! 겉보기엔 훌륭한 심판 같다.
- 하지만 실제 Fail 10개를 **단 1개도 못 잡은 깡통 심판**이다.

이처럼 불균형한 채점에서는 **“우연히 찍어도 맞을 확률($p_e$)”**을 빼고 순수한 일치도를 재야 한다. 그 표준 지표가 **코헨의 카파(Cohen's Kappa, $\kappa$)**다.

---

## 2.2 코헨의 카파 (Cohen's Kappa, $\kappa$) 수식과 손계산

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

- **$p_o$ (관측 일치율):** 사람과 LLM이 실제로 같은 판정을 내린 비율.
- **$p_e$ (우연 기대 일치율):** 두 평가자가 서로 무관하게 각자의 Pass/Fail 비율대로 찍었을 때 우연히 겹칠 확률.

$$
p_e = P(\text{사람 Pass})\cdot P(\text{LLM Pass}) + P(\text{사람 Fail})\cdot P(\text{LLM Fail})
$$

### [대조 보기] 깡통 심판 vs 진짜 심판 (사람 기준 Pass 90%, Fail 10%)

| 심판 유형 | 관측 일치율 ($p_o$) | 우연 일치율 ($p_e$) | **Cohen's $\kappa$** | 해석 |
|---|---|---|---|---|
| **깡통 심판** *(100% Pass)* | `0.90` | `0.90×1.00 + 0.10×0.00 = 0.90` | **`0.00`** | 우연과 똑같음 (쓸모없음!) |
| **괜찮은 심판** *(TP 88, TN 7, FP 3, FN 2)* | `0.95` | `0.90×0.91 + 0.10×0.09 = 0.828` | **`0.71`** | **실질적 일치 (Substantial)** |

### $\kappa$ 해석 기준 (Landis & Koch)
- `≤ 0.20`: 미미함 (사용 불가)
- `0.21 ~ 0.40`: 보통 (루브릭 재설계 필요)
- `0.41 ~ 0.60`: 중등도 (보조 참고용)
- **`0.61 ~ 0.80`: 실질적 일치 (실무 LLM 심판 통과 기준선, 보통 $\kappa \ge 0.7$ 권장)**
- `0.81 ~ 1.00`: 거의 완벽한 일치

---

## 2.3 다수 평가자·등급 척도(1~5점)일 때: Krippendorff's Alpha ($\alpha$)

코헨의 카파는 **평가자 2명 × 명목 범주**가 기본이다.
평가자가 3명 이상이거나, 1~5점 리커트 척도(4점 vs 5점은 1점 vs 5점보다 덜 틀림)이거나, 일부 문항에 결측이 있을 때는 **크리펜도르프의 알파(Krippendorff's $\alpha$)**를 쓴다.

$$
\alpha = 1 - \frac{D_o}{D_e}
$$

- **$D_o$:** 평가자들 사이의 실제 불일치 정도 (점수 차이 제곱 등 척도에 맞는 거리 함수 적용)
- **$D_e$:** 우연히 기대되는 불일치 정도 *(실무 권장 기준: $\alpha \ge 0.67$ 잠정 허용, $\alpha \ge 0.80$ 신뢰 가능)*

---

## 2.4 LLM-as-a-Judge 3대 편향과 검증 루프

| 편향 | 증상 | 실전 예방법 |
|---|---|---|
| **① 위치 편향 (Position Bias)** | A/B 비교 시 항상 첫 번째(또는 두 번째) 응답을 더 좋게 평가 | **순서 스왑(A→B, B→A 두 번 채점)** 후 일관된 결과만 인정 |
| **② 길이 편향 (Verbosity Bias)** | 내용보다 길고 장황한 답변에 높은 점수 부여 | 루브릭에 “불필요한 장황함 감점” 명시, 정답 근거 체크리스트화 |
| **③ 자기 선호 (Self-Preference)** | 같은 계열 모델이 쓴 문체를 더 높게 평가 | **생성 모델과 다른 계열의 심판 모델** 사용 + 사람 골든셋 대조 |

```mermaid
flowchart LR
    classDef h fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef j fill:#fef3c7,stroke:#d97706,color:#92400e
    classDef g fill:#ecfdf5,stroke:#059669,color:#065f46

    Gold["사람 골든셋 채점<br>(50~100문항)"]:::h --> Judge["LLM 심판 채점<br>(순서 스왑 + 루브릭)"]:::j
    Judge --> Kappa{"Cohen's κ ≥ 0.7?"}:::j
    Kappa -->|"미달"| Fix["루브릭·예시 수정<br>편향 원인 분석"]:::h
    Fix --> Judge
    Kappa -->|"통과"| Auto["대규모 자동 Eval 배포"]:::g
```

---

## 2.5 [3축 지식 정리]

- **원리 (What):** Cohen's $\kappa$와 Krippendorff's $\alpha$는 단순 일치율에서 **우연히 겹칠 확률을 제거**해 평가자(사람 vs LLM 심판) 간 진짜 일치도를 잰다.
- **보는 법 (How):** 자동 LLM 심판을 대규모로 돌리기 전에 반드시 사람 골든셋 50~100문항과 대조해 **$\kappa \ge 0.7$**을 통과시킨다.
- **함정과 경계 (When / Limit):** 심판 자체의 신뢰도($\kappa$)를 검증하지 않은 채 자동 Eval 점수만 최적화하면, 실제 품질이 아니라 **LLM 심판의 길이·문체 편향에 과적합**하게 된다.
