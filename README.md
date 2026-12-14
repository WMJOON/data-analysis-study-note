# 데이터 분석 · 머신러닝 학습 노트 (`data-analysis-study-note`)

> **버전:** `v0.5` · **구성:** 개념 노트 10트랙 38편 · 실습·지표 예제 14개 폴더(Python 15종 + 지표·설계·리뷰 9편) · 통합 사례 4종 · **공개 범위:** `Public` · **자매 노트:** [w3c-ontology-study-notes](https://github.com/WMJOON/w3c-ontology-study-notes)
>
> **작성자 LinkedIn:** [무준 우 (LinkedIn)](https://www.linkedin.com/in/%EB%AC%B4%EC%A4%80-%EC%9A%B0-b5737a239/)

“**온톨로지(명시적 도메인 구조·공리·검증) 위에 데이터 분석·통계·머신러닝(확률·패턴·예측)을 더해 보자**”는 취지로 정리하는 학습 필기노트입니다.

---

## 폴더 구조

```text
data-analysis-study-note/
├── docs/                     # 레퍼런스 가이드 (로드맵 · 용어사전 · 비교표 · 파라미터 · DDS)
│   ├── 01-학습_로드맵.md
│   ├── 02-분석기법_용어사전.md
│   ├── 03-알고리즘_특성별_비교표.md
│   ├── 04-알고리즘_파라미터_가이드.md
│   └── dds/                  # DDS Turtle ABox + SHACL 검증 결과
└── notes/
    ├── 01-concepts/          # 순수 원리·이론 개념 노트 (Track 1 확률분포 ~ Track 10 평가통계 · 38편)
    ├── 02-examples/          # 실습·실무 예제 (Python 코드 실습 01~11 · 지표/설계/리뷰 12~14)
    └── 03-cases/             # 실무 통합 사례집 (4종 · 글 + 원문 링크 + 실행 스크립트)
```

---

## 빠른 바로가기

| 영역 | 바로가기 | 요약 |
|---|---|---|
| **개념 노트** | [notes/01-concepts/README.md](notes/01-concepts/README.md) | Track 1~10 전체 38편 상세 목차 (확률분포 → 통계 → 베이즈 → 인과 → 다변량 → ML → 그래프 → 심화 → KG ML → LLM Eval) |
| **실습·지표 예제** | [notes/02-examples/README.md](notes/02-examples/README.md) | Python 실행 실습 11개 폴더(15종) + 비즈니스 지표·설계·리뷰 실무 예제 3개 폴더(9편) |
| **통합 사례** | [notes/03-cases/README.md](notes/03-cases/README.md) | A/B 의사결정 · 온톨로지 리스크 ML · RAG Eval · KGE/GNN 벤치마크 4개 사례 |
| **레퍼런스** | [로드맵](docs/01-학습_로드맵.md) · [용어사전](docs/02-분석기법_용어사전.md) · [특성별 비교표](docs/03-알고리즘_특성별_비교표.md) · [파라미터 가이드](docs/04-알고리즘_파라미터_가이드.md) | 전체 학습 순서, 기법 용어, 13영역 알고리즘 비교표, 핵심 파라미터 튜닝 기준 |
| **구조화 검증** | [docs/dds/구조화_결과.md](docs/dds/구조화_결과.md) | 전 문서 DDS(RDF/Turtle) 변환 및 SHACL 검증 결과 |

---

> **릴리스 이력:**
> - `v0.5` (2026-12-14) — `01-concepts/`를 순수 원리·이론 10트랙(38편)으로 전면 재편: **Track 1 확률분포(`01-distributions/`, 5편: 이산·연속/켤레·검정통계량·생존/대기시간/롱테일·선택 지도)** 신설, 실무 지표·설계·리뷰(`12-metrics`, `13-metric_design`, `14-review`)를 `02-examples/`로 이관 및 전 문서 상대 링크 일괄 갱신(깨진 링크 0건).
> - `v0.4` (2026-12-14) — 핵심 확률분포 가이드 신설, 베이즈 켤레 사전분포(`02`) 4대 켤레 짝꿍표 및 베타 분포 모양·사후분포 수축 곡선(`xychart-beta`) 추가, GitHub GFM·MathJax 전수 렌더링 보정.
> - `v0.3` (2026-12-11) — 13개 영역 알고리즘 특성별 비교표(도메인·태스크 지도 포함)·파라미터 가이드, 분야별 실습 예제 11개 폴더(15종: NLP·CV·Document AI·시계열·생존분석 포함) MD 해설+코드 번들링, 실무 통합 사례 4종(KGE·GNN 벤치마크 및 트리플 규모별 연산비용 포함), 혼동행렬 Matrix Seriation 8종·에러 진단 5종, 전 폴더 `README.md`·`NN-단어_단어` 명명 통일, DDS/SHACL `86/86 PASS`.
> - `v0.2` (2026-12-11) — Track 11(지식그래프 ML: KGE·GNN·TTL→ML), Track 12(LLM·에이전트 평가 통계: McNemar·Bootstrap·Kappa) 5편 및 Python 실습 추가.
> - `v0.1` (2026-12-11) — Track 1~10 전 트랙(37편), 수식(`$$...$$`), Mermaid 차트, 분석기법 용어 사전, Python 미니 실습 초판 공개.
