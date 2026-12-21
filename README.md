# 데이터 분석 · 머신러닝 학습 노트 (`data-analysis-study-note`)

> **버전:** `v0.9.0` · **구성:** 개념 노트 14트랙 49편 (통계·ML 10트랙 42편 + 비즈니스 모델링 4트랙 중 Track 12 7편) · 실습·지표 예제 17개 폴더(Python 18종 + 지표·설계·리뷰 9편) · 통합 사례 4종 · 꼬리 질문 `04-follow_up_questions/` · **공개 범위:** `Public` · **자매 노트:** [w3c-ontology-study-notes](https://github.com/WMJOON/w3c-ontology-study-notes)
>
> **작성자 LinkedIn:** [무준 우 (LinkedIn)](https://www.linkedin.com/in/%EB%AC%B4%EC%A4%80-%EC%9A%B0-b5737a239/)

“**온톨로지(명시적 도메인 구조·공리·검증) 위에 데이터 분석·통계·머신러닝(확률·패턴·예측)을 더해 보자**”는 취지로 정리하는 학습 필기노트입니다.

---

## 1. 저장소 설계 원칙: 이론(`01-concepts`)과 예제·실무(`02-examples`)의 분리

이 노트는 “**원리**(수학·통계·모델)”와 “**현장 적용**(비즈니스 지표·코드 실습·통합 사례)”이 섞이지 않도록 3단 계층으로 구성했습니다.

| 계층 | 역할 | 무엇이 들어 있나? |
|---|---|---|
| **`notes/01-concepts/`** | **순수 이론 · 원리 축** | **Track 1 확률분포**를 바닥에 두고, 빈도주의 검정 → 베이즈 → 인과추론 → 다변량 → 머신러닝 → 그래프 → 심화(생존분석·시계열·밴딧) → KG ML → LLM Eval까지 **수학·통계·알고리즘 원리만** 순서대로 쌓습니다. |
| **`notes/02-examples/`** | **적용 예제 · 실습 축** | 원리를 실제로 써보는 두 갈래를 묶습니다: **(1) `01~11`·`15` Python 실행 코드 + 결과 해설(16종)**, **(2) `12~14` 비즈니스 지표 읽기·지표 체계 설계·SQL/파이썬 리뷰 체크리스트(9편)**. |
| **`notes/03-cases/`** | **실무 통합 사례 축** | 여러 기법을 한 문제에 결합해 의사결정까지 끝내는 4개 통합 케이스(글 + 원문 링크 + 실행 스크립트). |

---

## 2. `v0.5` 구조 개편 안내 (이론·예제 재배치 지도)

기존 `v0.4`까지는 비즈니스 지표(`metrics`, `metric_design`)와 분석 리뷰(`review`)가 이론 트랙(`01-concepts/`)에 함께 섞여 있었고, 모든 통계·베이즈·생존분석의 토대인 **확률분포**가 독립 트랙으로 서 있지 못했습니다. `v0.5`에서 이를 전면 재배치했습니다.

| 구분 | 개편 전 (`v0.4`) | 개편 후 (`v0.5`) | 재배치 이유 |
|---|---|---|---|
| **확률분포** | `03-statistics/00-핵심_확률분포_가이드.md` *(1편)* | **`01-concepts/01-distributions/`** *(Track 1, 5편 신설)* | 이산·연속/켤레·검정통계량($t,\chi^2,F$)·생존/롱테일(지수·와이블·로그정규·파레토)을 모든 트랙의 출발점으로 격상 |
| **이론 트랙** | `03-statistics` ~ `12-eval_statistics` | **`01-concepts/02-statistics` ~ `10-eval_statistics`** | 순수 이론·알고리즘 10트랙(38편)으로 번호 재정렬 |
| **지표 읽기** | `01-concepts/01-metrics/` | **`02-examples/12-metrics/`** *(5편)* | 지표 정의·심슨의 역설·평균의 함정 등 비즈니스 실무 예제로 분리 |
| **지표 설계** | `01-concepts/02-metric_design/` | **`02-examples/13-metric_design/`** *(3편)* | NSM·퍼널·리텐션·LTV/CAC 등 프로덕트 설계 실무로 분리 |
| **분석 리뷰** | `01-concepts/09-review/` | **`02-examples/14-review/`** *(1편)* | SQL·파이썬 쿼리 리뷰 체크리스트를 실무 예제 축으로 통합 |

---

## 3. 폴더 구조

```text
data-analysis-study-note/
├── docs/                     # 레퍼런스 가이드 (로드맵 · 용어사전 · 비교표 · 파라미터 · DDS)
│   ├── 01-학습_로드맵.md
│   ├── 02-분석기법_용어사전.md
│   ├── 03-알고리즘_특성별_비교표.md
│   ├── 04-알고리즘_파라미터_가이드.md
│   └── dds/                  # DDS Turtle ABox + SHACL 검증 결과 (109/109 PASS)
└── notes/
    ├── 01-concepts/          # 순수 원리·이론 개념 노트 (Track 1 확률분포 ~ Track 14 사업 전략 · 49편)
    │   ├── 01-distributions/ #   Track 1. 확률분포 (25종: 이산 · 연속/켤레 · 검정 · 생존/극단값 · 다변량/ML · 선택 지도)
    │   ├── 02-statistics/    #   Track 2. 빈도주의 기초통계 검정
    │   ├── 03-bayesian/      #   Track 3. 베이즈 통계
    │   ├── 04-causality/     #   Track 4. 실험(A/B)과 인과 추론
    │   ├── 05-multivariate/  #   Track 5. 다변량 분석과 차원 축소
    │   ├── 06-machine_learning/ # Track 6. 머신러닝 핵심
    │   ├── 07-graph_analysis/   # Track 7. 그래프(네트워크) 분석
    │   ├── 08-advanced/      #   Track 8. 실전 심화 (랭킹 · 시계열 · 밴딧 · 생존분석)
    │   ├── 09-kg_ml/         #   Track 9. 지식그래프 ML (KGE · GNN · TTL→ML)
    │   ├── 10-eval_statistics/  # Track 10. LLM · 에이전트 평가 통계
    │   ├── 11-microeconomics/   # Track 11. 미시경제학 (작성 예정)
    │   ├── 12-managerial_accounting/ # Track 12. 관리회계와 재무 모델링 (7편)
    │   ├── 13-operations_research/   # Track 13. 경영과학과 운영연구 (작성 예정)
    │   └── 14-business_strategy/     # Track 14. 사업 전략과 경제적 가치 (작성 예정)
    ├── 02-examples/          # 적용 예제 · 실습 (15개 폴더)
    │   ├── 01 ~ 11 · 15      #   Python 코드 실습 번들 (16종 해설 MD + 실행 스크립트)
    │   ├── 12-metrics/       #   비즈니스 지표 읽기 예제 (5편)
    │   ├── 13-metric_design/ #   프로덕트 지표 체계 설계 (3편)
    │   └── 14-review/        #   SQL · 파이썬 분석 결과 리뷰 체크리스트 (1편)
    ├── 03-cases/             # 실무 통합 사례집 (4종 · 글 + 원문 링크 + 실행 스크립트)
    └── 04-follow_up_questions/ # 꼬리 질문 · 개념 경계 비교 · 직관 점검 Q&A
```

---

## 4. 빠른 바로가기

| 영역 | 바로가기 | 요약 |
|---|---|---|
| **개념 노트** | [notes/01-concepts/README.md](notes/01-concepts/README.md) | Track 1~14 전체 49편 상세 목차 (확률분포 → 통계 → … → LLM Eval → 미시경제학 · 관리회계 · 경영과학 · 사업 전략) |
| **실습·지표 예제** | [notes/02-examples/README.md](notes/02-examples/README.md) | Python 실행 실습 14개 폴더(18종) + 비즈니스 지표·설계·리뷰 실무 예제 3개 폴더(9편) |
| **통합 사례** | [notes/03-cases/README.md](notes/03-cases/README.md) | A/B 의사결정 · 온톨로지 리스크 ML · RAG Eval · KGE/GNN 벤치마크 4개 사례 |
| **꼬리 질문** | [notes/04-follow_up_questions/README.md](notes/04-follow_up_questions/README.md) | 공부 중 떠오른 꼬리 질문 · 개념 경계 비교 · 직관 점검 Q&A |
| **레퍼런스** | [로드맵](docs/01-학습_로드맵.md) · [용어사전](docs/02-분석기법_용어사전.md) · [특성별 비교표](docs/03-알고리즘_특성별_비교표.md) · [파라미터 가이드](docs/04-알고리즘_파라미터_가이드.md) | 전체 학습 순서, 기법 용어, 13영역 알고리즘 비교표, 핵심 파라미터 튜닝 기준 |
| **구조화 검증** | [docs/dds/구조화_결과.md](docs/dds/구조화_결과.md) | 전 문서 DDS(RDF/Turtle) 변환 및 SHACL 검증 결과 (`109/109 PASS`) |

---

> **릴리스 이력:**
> - `v0.9.0` (2026-12-21) — Track 6-07(**결측치 메커니즘과 보완 기술**: MCAR·MAR·MNAR 진단 한계, MICE·다중 대치·Rubin's Rules 구분, 구조적 결측 `N/A` vs OWA, 결측 패턴 분석, Delta Adjustment MNAR 민감도 분석, GBDT 라이브러리별 Native 처리 차이, 비상장기업 재무데이터 시장 규모 추정 사례) 신설 및 [알고리즘 특성별 비교표](docs/03-알고리즘_특성별_비교표.md) 보강, 꼬리 질문·개념 점검 계층 **`notes/04-follow_up_questions/`** 신설(`01-델타_조정_vs_엡실론_델타.md`).
> - `v0.8` (2026-12-20) — 비즈니스 모델링 4트랙(Track 11 미시경제학 · 12 관리회계와 재무 모델링 · 13 경영과학 · 14 사업 전략, 28편) 구조 신설 및 **Track 12 7편 작성**(재무제표 · 원가 구조 · CVP · ABC · 단위경제성 · 투자 타당성 · 재무 예측), 기존 통계 트랙 보강 계획과 프로덕트 분석 실습 18~24 계획을 로드맵에 반영, 개념 노트 수 표기 불일치(40·41·42편) 정정, DDS/SHACL `109/109 PASS`.
> - `v0.7` (2026-12-16) — Track 2-02(`p-value`) 직관(놀람 지수)·이항/Z-검정 손계산·조합 기호($\binom{n}{k} = {}_n\text{C}_k$)·`xychart-beta` 2종 보강, Track 10-01(`모델 비교`) 다중 클래스($K$개) 확장(Stuart-Maxwell·Macro-F1 Bootstrap·2대 함정) 추가, Track 10-03(`데이터셋 분포 검증과 평가셋 크기 설계`: MDE·KS·PSI·적대적 검증) 신설, 실습 예제 `16-two_sided_market`(양면시장 경제학 · 가격 구조 · 광고 피로 · 임계 질량 · Agent 멀티호밍 · CUSUM 위기 조기 감지 시뮬레이션 5종) 신설, DDS/SHACL `97/97 PASS`.
> - `v0.6` (2026-12-15) — Track 8에 **추천 시스템 알고리즘 지도**(`08-advanced/05`) 신설(협업·콘텐츠 기반 필터링, 행렬 분해·FM, Learning to Rank, Two-Tower, 순차 추천, 문맥 밴딧, 후보 생성→랭킹→리랭킹 구조, **리랭킹 상세(MMR 계산 예제·하드/소프트 제약·평가)**, 공부 순서), 실습 예제 `15-monte_carlo`(몬테카를로 사업 수익성 시뮬레이션) 추가, DDS/SHACL `95/95 PASS`.
> - `v0.5` (2026-12-14) — `01-concepts/`를 순수 원리·이론 10트랙(39편)으로 전면 재편: **Track 1 확률분포(`01-distributions/`, 6편 · 25종: 이산·연속/켤레·검정통계량·생존/극단값·다변량/혼합/ML 정규화·선택 지도 + 파라미터 비교 차트·POE)** 신설, 실무 지표·설계·리뷰(`12-metrics`, `13-metric_design`, `14-review`)를 `02-examples/`로 이관, `README.md` 3단 설계·재배치 지도 명시 및 전 문서 상대 링크 일괄 갱신(201편 0건 통과).
> - `v0.4` (2026-12-14) — 핵심 확률분포 가이드 신설, 베이즈 켤레 사전분포(`02`) 4대 켤레 짝꿍표 및 베타 분포 모양·사후분포 수축 곡선(`xychart-beta`) 추가, GitHub GFM·MathJax 전수 렌더링 보정.
> - `v0.3` (2026-12-11) — 13개 영역 알고리즘 특성별 비교표(도메인·태스크 지도 포함)·파라미터 가이드, 분야별 실습 예제 11개 폴더(15종: NLP·CV·Document AI·시계열·생존분석 포함) MD 해설+코드 번들링, 실무 통합 사례 4종(KGE·GNN 벤치마크 및 트리플 규모별 연산비용 포함), 혼동행렬 Matrix Seriation 8종·에러 진단 5종, 전 폴더 `README.md`·`NN-단어_단어` 명명 통일, DDS/SHACL `86/86 PASS`.
> - `v0.2` (2026-12-11) — Track 11(지식그래프 ML: KGE·GNN·TTL→ML), Track 12(LLM·에이전트 평가 통계: McNemar·Bootstrap·Kappa) 5편 및 Python 실습 추가.
> - `v0.1` (2026-12-11) — Track 1~10 전 트랙(37편), 수식(`$$...$$`), Mermaid 차트, 분석기법 용어 사전, Python 미니 실습 초판 공개.
