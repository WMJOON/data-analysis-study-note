# 08. 자연어처리 (Natural Language Processing) 실습 예제 (`08-natural_language_processing/`)

> **상위 목차:** [02-examples/README.md](../README.md) · [도메인·태스크별 평가지표 지도](../../../docs/03-알고리즘_특성별_비교표.md#13-도메인--태스크별-평가지표-및-에러-진단-지도-cv--문서-ai--nlp)
>
> NLP 태스크별 혼동행렬 재배열·에러 진단·평가 실습 모음입니다.

## 수록 태스크 예제

| 번호 | 태스크 예제 (바로 읽기) | 실행 코드 | 다루는 내용 |
|---|---|---|---|
| 1 | [01. 인텐트 혼동행렬 재배열 · 조건부 엔트로피](01-intent_confusion.md) | [`01_intent_confusion.py`](01_intent_confusion.py) | 고객상담 6개 인텐트 OLO · Fiedler Vector 대각 블록화, 조건부 엔트로피 오염 클래스 탐지 |
| 2 | [02. 비지도 토픽 군집화 (K-Means vs DBSCAN 노이즈 분리)](02-unsupervised_topic_clustering.md) | [`02_unsupervised_topic_clustering.py`](02_unsupervised_topic_clustering.py) | 라벨 없는 CS 문의 200건에서 노이즈(`-1`) 자동 분리, ARI·실루엣 비교 |
