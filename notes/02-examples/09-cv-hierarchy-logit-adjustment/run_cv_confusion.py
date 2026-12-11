"""
09. 컴퓨터비전(CV) 이미지 6클래스 — 계층(Superclass) 오류 분해 + 사후 로짓 보정(Logit Adjustment)
- 필요 패키지: numpy
"""
import numpy as np


def main():
    classes = ["허스키", "늑대", "리트리버", "승용차", "트럭", "버스"]
    superclass = {0: "동물", 1: "동물", 2: "동물", 3: "탈것", 4: "탈것", 5: "탈것"}
    priors = np.array([300, 40, 160, 500, 160, 40], dtype=float)
    priors /= priors.sum()

    rng = np.random.default_rng(42)
    y_true = np.repeat(np.arange(6), 100)
    logits = rng.normal(0, 0.9, size=(600, 6))
    for i, y in enumerate(y_true):
        logits[i, y] += 2.2
        if y == 1:
            logits[i, 0] += 1.0  # 늑대 -> 허스키 (배경 편향)
        elif y == 5:
            logits[i, 4] += 0.9  # 버스 -> 트럭 (외형 유사)

    biased_logits = logits + np.log(priors)
    pred_raw = biased_logits.argmax(axis=1)
    pred_adj = (biased_logits - 1.0 * np.log(priors)).argmax(axis=1)

    for tag, pred in [("보정 전 (불균형 편향)", pred_raw), ("사후 로짓 보정 후 (tau=1.0)", pred_adj)]:
        recalls = [(pred[y_true == c] == c).mean() for c in range(6)]
        wrong = pred != y_true
        fine_err = sum(superclass[t] == superclass[p] for t, p in zip(y_true[wrong], pred[wrong]))
        coarse_err = int(wrong.sum()) - fine_err
        print(f"\n[{tag}]")
        for c, r in zip(classes, recalls):
            print(f"  {c:<5}: Recall = {r*100:5.1f}%")
        print(f"  Macro Recall: {np.mean(recalls)*100:.1f}%")
        print(f"  오류 분해: 총 {int(wrong.sum())}건 = 같은 상위범주(Fine) {fine_err}건 / 다른 범주(Coarse·치명) {coarse_err}건")


if __name__ == "__main__":
    main()
