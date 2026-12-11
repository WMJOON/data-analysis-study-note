"""
10. 문서 분류(Document AI) 재무 문서 4종 — OCR Error Slicing + Confident Learning 라벨 오류 탐지
- 필요 패키지: numpy
"""
import numpy as np


def main():
    rng = np.random.default_rng(7)
    n = 400
    y_true_clean = rng.integers(0, 4, size=n)

    # 스캔 품질(OCR confidence): 75% 정상(0.85~0.99), 25% 저화질(0.45~0.80)
    low_ocr = rng.random(n) < 0.25

    # 실제 데이터셋에 5%(20건)의 사람 라벨링 오류(Label Noise) 주입
    y_noisy = y_true_clean.copy()
    noise_idx = rng.choice(n, size=20, replace=False)
    for idx in noise_idx:
        y_noisy[idx] = (y_true_clean[idx] + 1) % 4

    # 분류 모델 예측 확률 시뮬레이션
    probs = np.full((n, 4), 0.05)
    for i in range(n):
        c = y_true_clean[i]
        if low_ocr[i]:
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

    # 1. OCR 품질 Error Slicing
    acc_all = (y_pred == y_noisy).mean()
    acc_high = (y_pred[~low_ocr] == y_noisy[~low_ocr]).mean()
    acc_low = (y_pred[low_ocr] == y_noisy[low_ocr]).mean()
    print("[1. OCR 품질 Error Slicing]")
    print(f"  전체 정확도          : {acc_all*100:.1f}% (n={n})")
    print(f"  정상 스캔 (OCR>=0.85): {acc_high*100:.1f}% (n={int((~low_ocr).sum())})")
    print(f"  저화질 스캔 (OCR<0.85): {acc_low*100:.1f}% (n={int(low_ocr.sum())})")

    # 2. 간이 Confident Learning (확신 임계값 >= 0.75)
    flagged = [i for i in range(n) if int(probs[i].argmax()) != y_noisy[i] and probs[i].max() >= 0.75]
    true_noise_set = set(noise_idx.tolist())
    hits = len(set(flagged) & true_noise_set)
    print("\n[2. Confident Learning 간이 라벨 오류 탐지 (임계값 >= 0.75)]")
    print(f"  실제 라벨 오류: {len(true_noise_set)}건 | 탐지 후보: {len(flagged)}건 | 적중: {hits}건")
    print(f"  정밀도: {hits/max(len(flagged),1)*100:.1f}%, 재현율: {hits/len(true_noise_set)*100:.1f}%")


if __name__ == "__main__":
    main()
