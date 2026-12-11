"""
08. 다중 분류 혼동행렬 재배열(Matrix Seriation) & 에러 진단 3대 도메인 실습
- 도메인 1 (NLP): 고객상담 6개 인텐트 -> OLO / Fiedler Vector 대각 블록화 + 조건부 엔트로피
- 도메인 2 (CV): 이미지 6클래스(동물·탈것) -> 계층(Superclass) 혼동 분해 + 사후 로짓 보정(Logit Adjustment)
- 도메인 3 (Document AI): 재무 문서 4종 -> OCR 신뢰도 Error Slicing + Confident Learning 라벨 오류 탐지
- 필요 패키지: numpy, scipy
"""
import math
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform


def print_matrix(labels: list[str], mat: np.ndarray, title: str):
    print(f"\n[{title}]")
    header = "실제\\예측".ljust(10) + "".join(f"{lb[:4]:>7}" for lb in labels)
    print(header)
    for lb, row in zip(labels, mat):
        print(f"{lb[:4]:<10}" + "".join(f"{int(v):>7d}" for v in row))


def demo_nlp_seriation():
    print("=" * 65)
    print("도메인 1. NLP 고객상담 6개 인텐트 — 혼동행렬 재배열 + 조건부 엔트로피")
    print("=" * 65)
    # 가나다순으로 섞여 있는 6개 인텐트
    labels = ["결제오류", "배송지연", "송장누락", "오배송", "카드거절", "환불요청"]
    # 실제 블록 구조: {결제오류(0), 카드거절(4), 환불요청(5)} / {배송지연(1), 송장누락(2), 오배송(3)}
    # + '환불요청(5)'이 Fallback처럼 다양한 문의를 일부 흡수
    C = np.array([
        [72,  1,  0,  0, 18,  9],  # 결제오류
        [ 0, 74, 15,  9,  0,  2],  # 배송지연
        [ 0, 14, 76,  8,  0,  2],  # 송장누락
        [ 1,  8, 10, 75,  0,  6],  # 오배송
        [20,  0,  0,  0, 71,  9],  # 카드거절
        [10,  4,  3,  5,  8, 70],  # 환불요청
    ], dtype=float)

    print_matrix(labels, C, "재배열 전 (가나다순 — 오분류가 사방에 흩어짐)")

    # 1. OLO (Hierarchical Clustering + Optimal Leaf Ordering)
    C_norm = C / C.sum(axis=1, keepdims=True)
    S = 0.5 * (C_norm + C_norm.T)
    np.fill_diagonal(S, 1.0)
    dist = np.clip(1.0 - S, 0.0, None)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    Z_opt = optimal_leaf_ordering(Z, condensed)
    olo_order = list(leaves_list(Z_opt))

    reordered_labels = [labels[i] for i in olo_order]
    C_olo = C[np.ix_(olo_order, olo_order)]
    print_matrix(reordered_labels, C_olo, "OLO 재배열 후 (결제 3x3 · 배송 3x3 대각 블록 형성!)")

    # 2. Spectral Seriation (Fiedler Vector)
    W = 0.5 * (C + C.T)
    np.fill_diagonal(W, 0.0)
    L = np.diag(W.sum(axis=1)) - W
    eigvals, eigvecs = np.linalg.eigh(L)
    fiedler = eigvecs[:, 1]
    spec_order = list(np.argsort(fiedler))
    print("\nFiedler Vector 정렬 순서:", [labels[i] for i in spec_order])

    # 3. 조건부 엔트로피 H(Y | Y_hat = k) — 오염된 예측 클래스 탐지
    print("\n[조건부 엔트로피 H(Y | Y_hat = k) — 높을수록 오염된 예측 클래스]")
    col_sums = C.sum(axis=0)
    entropies = []
    for k, lb in enumerate(labels):
        probs = C[:, k] / col_sums[k]
        h = -sum(p * math.log2(p) for p in probs if p > 0)
        entropies.append((h, lb, int(col_sums[k])))
    for h, lb, cnt in sorted(entropies, reverse=True):
        print(f"  예측='{lb}': H = {h:.3f} bits (총 예측 {cnt}건)")


def demo_cv_hierarchy_and_logit_adjustment():
    print("\n" + "=" * 65)
    print("도메인 2. 컴퓨터비전 (이미지 6클래스) — 계층 혼동 + 사후 로짓 보정")
    print("=" * 65)
    # 2개 상위 범주(Superclass): 동물{허스키, 늑대, 리트리버} vs 탈것{승용차, 트럭, 버스}
    # 불균형 설정: 승용차(500장), 허스키(300장) 다수 / 늑대(40장), 버스(40장) 소수
    classes = ["허스키", "늑대", "리트리버", "승용차", "트럭", "버스"]
    superclass = {0: "동물", 1: "동물", 2: "동물", 3: "탈것", 4: "탈것", 5: "탈것"}
    priors = np.array([300, 40, 160, 500, 160, 40], dtype=float)
    priors /= priors.sum()

    rng = np.random.default_rng(42)
    # 테스트셋 600장 (클래스당 100장 균등 평가), 모델 로짓에 다수 클래스 편향(+log prior) 반영
    y_true = np.repeat(np.arange(6), 100)
    logits = rng.normal(0, 0.9, size=(600, 6))
    for i, y in enumerate(y_true):
        logits[i, y] += 2.2
        # 같은 상위 범주 내 유사 혼동 (예: 허스키 <-> 늑대, 트럭 <-> 버스)
        if y == 1:
            logits[i, 0] += 1.0  # 늑대 -> 허스키 배경 편향
        elif y == 5:
            logits[i, 4] += 0.9  # 버스 -> 트럭 외형 혼동
    # 학습 데이터 불균형으로 인한 로짓 편향 추가
    biased_logits = logits + np.log(priors)

    pred_raw = biased_logits.argmax(axis=1)
    # 사후 로짓 보정 (Post-hoc Logit Adjustment, tau=1.0)
    adj_logits = biased_logits - 1.0 * np.log(priors)
    pred_adj = adj_logits.argmax(axis=1)

    for tag, pred in [("보정 전 (불균형 편향)", pred_raw), ("사후 로짓 보정 후 (tau=1.0)", pred_adj)]:
        recalls = [(pred[y_true == c] == c).mean() for c in range(6)]
        # 오류를 상위 범주 내(Fine) vs 상위 범주 간(Coarse)으로 분해
        wrong = pred != y_true
        fine_err = sum(superclass[t] == superclass[p] for t, p in zip(y_true[wrong], pred[wrong]))
        coarse_err = int(wrong.sum()) - fine_err
        print(f"\n[{tag}]")
        print(f"  전체 Macro Recall: {np.mean(recalls)*100:.1f}% | 소수 클래스 Recall -> 늑대: {recalls[1]*100:.1f}%, 버스: {recalls[5]*100:.1f}%")
        print(f"  오류 분해: 총 {int(wrong.sum())}건 = 같은 상위범주 내(Fine) {fine_err}건 / 다른 범주(Coarse·치명) {coarse_err}건")


def demo_document_ai_slicing_and_cleanlab():
    print("\n" + "=" * 65)
    print("도메인 3. 문서 분류 (Document AI) — OCR Error Slicing + 라벨 오류 탐지")
    print("=" * 65)
    rng = np.random.default_rng(7)
    n = 400
    # 4종 문서: 견적서(0), 발주서(1), 거래명세서(2), 세금계산서(3)
    doc_types = ["견적서", "발주서", "거래명세서", "세금계산서"]
    y_true_clean = rng.integers(0, 4, size=n)

    # 스캔 품질(OCR confidence): 75% 정상(0.85~0.99), 25% 저화질(0.45~0.80)
    low_ocr = rng.random(n) < 0.25
    ocr_conf = np.where(low_ocr, rng.uniform(0.45, 0.80, n), rng.uniform(0.85, 0.99, n))

    # 실제 데이터셋에 5%(20건)의 사람 라벨링 오류(Label Noise) 주입
    y_noisy = y_true_clean.copy()
    noise_idx = rng.choice(n, size=20, replace=False)
    for idx in noise_idx:
        y_noisy[idx] = (y_true_clean[idx] + 1) % 4

    # 모델 예측 확률 시뮬레이션 (저화질 OCR일수록 정확도 급락, 라벨 오류와 무관하게 진짜 문서 유형 반영)
    probs = np.full((n, 4), 0.05)
    for i in range(n):
        c = y_true_clean[i]
        if low_ocr[i]:
            # OCR 깨지면 인접 레이아웃 문서와 강하게 혼동
            if rng.random() < 0.52:
                probs[i, c] = 0.55
                probs[i, (c + 1) % 4] = 0.35
            else:
                probs[i, (c + 1) % 4] = 0.62
                probs[i, c] = 0.28
        else:
            probs[i, c] = 0.88
            probs[i, (c + 1) % 4] = 0.07
    probs /= probs.sum(axis=1, keepdims=True)
    y_pred = probs.argmax(axis=1)

    # 1. OCR 품질 기준 Error Slicing (오류 원인이 모델인지 앞단 OCR인지 분리)
    acc_all = (y_pred == y_noisy).mean()
    acc_high = (y_pred[~low_ocr] == y_noisy[~low_ocr]).mean()
    acc_low = (y_pred[low_ocr] == y_noisy[low_ocr]).mean()
    print(f"[OCR 품질 Error Slicing]")
    print(f"  전체 정확도          : {acc_all*100:.1f}% (n={n})")
    print(f"  정상 스캔 (OCR>=0.85): {acc_high*100:.1f}% (n={int((~low_ocr).sum())})")
    print(f"  저화질 스캔 (OCR<0.85): {acc_low*100:.1f}% (n={int(low_ocr.sum())})  <-- 핵심 실패 슬라이스!")

    # 2. 간이 Confident Learning: 주어진 라벨과 다른 클래스 확률이 임계값(0.75) 이상인 샘플 탐지
    flagged = []
    for i in range(n):
        best_c = int(probs[i].argmax())
        if best_c != y_noisy[i] and probs[i, best_c] >= 0.75:
            flagged.append(i)
    true_noise_set = set(noise_idx.tolist())
    hits = len(set(flagged) & true_noise_set)
    print(f"\n[Confident Learning 간이 라벨 오류 탐지 (확신 임계값 >= 0.75)]")
    print(f"  주입된 실제 라벨 오류: {len(true_noise_set)}건")
    print(f"  자동 탐지된 후보     : {len(flagged)}건 (이 중 진짜 라벨 오류 {hits}건 적중 -> 정밀도 {hits/max(len(flagged),1)*100:.1f}%, 재현율 {hits/len(true_noise_set)*100:.1f}%)")


if __name__ == "__main__":
    demo_nlp_seriation()
    demo_cv_hierarchy_and_logit_adjustment()
    demo_document_ai_slicing_and_cleanlab()
