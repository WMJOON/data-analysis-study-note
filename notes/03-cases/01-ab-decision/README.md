---
title: 사례 01. 전환율 착시와 A/B 의사결정
category: 실무 통합 사례
order: 1
parent: "../README.md"
next: "[사례 02. 온톨로지 기반 기업 리스크 ML](../02-ontology-risk-ml/README.md)"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 사례, 심슨의역설, SRM, 카이제곱, 베이즈AB]
---

# 사례 01. 전환율 착시와 A/B 의사결정

> **질문:** 결제 화면 개편(B안) 후 전체 전환율이 `26% → 16%`로 떨어졌다. 롤백해야 할까?
> **동봉 스크립트:** [`run_case.py`](run_case.py) (`python3 notes/03-cases/01-ab-decision/run_case.py`, 표준 라이브러리만 사용)
> **연결 개념:** [비율·심슨의 역설](../../01-concepts/01-metrics/02-비율과_변화율의_함정.md) · [카이제곱 검정](../../01-concepts/03-statistics/04-범주와_비율_비교_카이제곱_검정.md) · [베이즈 A/B](../../01-concepts/04-bayesian/03-신용구간과_베이즈_AB테스트.md) · [A/B 실패 패턴](../../01-concepts/05-causality/02-AB테스트_설계와_실패_패턴.md)

---

## 1. 문제 상황

결제 UI를 개편한 뒤 1주일 차 보고서에서 전체 전환율이 급락했다는 경보가 떴다.
- **기존 A안:** 1,000명 중 260명 구매 (**26.0%**)
- **개편 B안:** 1,000명 중 160명 구매 (**16.0%**)

단순 비교만 보면 B안은 대참사다. 하지만 바로 롤백하지 않고 **4단계 진단 순서**를 밟는다.

---

## 2. 4단계 진단 흐름

```mermaid
flowchart LR
    classDef w fill:#fef2f2,stroke:#dc2626,color:#991b1b
    classDef c fill:#fef3c7,stroke:#d97706,color:#92400e
    classDef o fill:#ecfdf5,stroke:#059669,color:#065f46

    S1["1. SRM 배분 점검<br>모바일·웹 비중 불균형 발견"]:::w --> S2["2. 세그먼트 절단<br>심슨의 역설 확인 (둘 다 +2%p↑)"]:::c
    S2 --> S3["3. 정상 재실험 (각 500명)<br>10% vs 14%: 카이제곱 p=0.052"]:::c
    S3 --> S4["4. 베이즈 리스크 판정<br>P(B>A)=97.4%, 기대손실 0.02%p -> 배포"]:::o
```

### Step 1. SRM(표본 비율 불일치) & 구성비 점검
기기별로 쪼개보니 B안 라우팅 버그 때문에 **원래 전환율이 낮은 모바일 트래픽이 B안에 80% 몰려 있었다.**
- 카이제곱 적합도 검정으로 기기별 배분 비율을 확인하자 즉시 `p < 0.001` (SRM 발생 → 1차 실험 무효!).

### Step 2. 세그먼트 절단 (심슨의 역설 확인)
기기별로 나눠보니 실제로는 **모바일(`10% → 12%`)과 웹(`30% → 32%`) 모두 B안이 +2%p 더 높았다.** 전체 평균만 보고 롤백했다면 좋은 개편을 버릴 뻔했다.

### Step 3. 버그 수정 후 정상 재실험 (모바일 각 500명: 10% vs 14%)
- **빈도주의 카이제곱:** $\chi^2 = 3.788$, `p = 0.0516` → 0.05 문턱에 아슬아슬하게 걸림.
- **가드레일 확인:** 환불률·CS 문의율·P95 로딩 시간 모두 변동 없음.

### Step 4. 베이즈 A/B로 최종 의사결정
- **승리 확률:** $P(\theta_B > \theta_A) = \mathbf{97.4\%}$
- **B 선택 시 기대 손실:** **`0.02%p`** (틀려도 손해가 극미함)
- **결론:** 롤백 비용이 낮은 UI 개편이므로, 1주일 추가 대기 대신 **B안 점진 배포 + 사후 모니터링**으로 의사결정.

---

## 3. 실행 및 원문 레퍼런스

```bash
python3 notes/03-cases/01-ab-decision/run_case.py
```

- **SRM 진단 원문 (KDD 2019):** Fabijan et al., *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners* — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/diagnosing-sample-ratio-mismatch-in-online-controlled-experiments-a-taxonomy-and-rules-of-thumb-for-practitioners/)
- **심슨의 역설 고전:** Simpson (1951), *The Interpretation of Interaction in Contingency Tables* — [Wikipedia 개요](https://en.wikipedia.org/wiki/Simpson%27s_paradox)
- **베이즈 A/B 기대 손실(Expected Loss):** Stucchio (2015), *Bayesian A/B Testing at VWO* — [VWO Whitepaper](https://vwo.com/downloads/VWO_SmartStats_technical_whitepaper.pdf)
