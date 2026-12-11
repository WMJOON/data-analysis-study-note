# 11. 시계열 · 생존 분석 실습 예제 (`11-time_series_and_survival/`)

> **상위 목차:** [02-examples/README.md](../README.md) · [시계열·이상탐지·생존분석 비교표](../../../docs/03-알고리즘_특성별_비교표.md#6-시계열-예측--이상-탐지--생존-분석)
>
> 시간축이 핵심인 **시계열 계절성 분해·이상 탐지**와 **중도절단 포함 구독 이탈 생존 분석(Kaplan-Meier)** 실습 모음입니다.

## 수록 태스크 예제

| 번호 | 태스크 예제 (바로 읽기) | 실행 코드 | 다루는 내용 |
|---|---|---|---|
| 1 | [01. 시계열 계절성 제거 전 vs 후 이상 탐지](01-time_series_anomaly.md) | [`01_time_series_anomaly.py`](01_time_series_anomaly.py) | 요일 계절성 제거 전(`TP=0`) vs 잔차 Z-score(`TP=2, FP=0`) 장애 적발 비교 |
| 2 | [02. 구독 이탈 Kaplan-Meier 생존 곡선](02-survival_kaplan_meier.md) | [`02_survival_kaplan_meier.py`](02_survival_kaplan_meier.py) | 우측 중도절단 포함 온보딩 완료(`83.7%`) vs 미완료(`41.3%`) 생존확률 비교 |
