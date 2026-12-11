"""
CV 02. 객체 탐지(Object Detection) IoU 계산 + TIDE 6종 오류 분해 미니 실습
- 외부 패키지 없이 Python 표준 라이브러리만으로 실행 가능
"""


def compute_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main():
    # 제조 불량 탐지 가상 이미지 10개 정답 박스 (id, class, bbox)
    gts = [
        (0, "scratch", (10, 10, 50, 50)),
        (1, "scratch", (100, 10, 140, 50)),
        (2, "dent",    (200, 10, 260, 70)),
        (3, "dent",    (10, 100, 70, 160)),
        (4, "stain",   (100, 100, 160, 160)),
        (5, "stain",   (200, 100, 260, 160)),
        (6, "scratch", (10, 200, 30, 220)),   # 소형 불량 (20x20)
        (7, "scratch", (60, 200, 80, 220)),   # 소형 불량 (20x20)
        (8, "dent",    (120, 200, 180, 260)),
        (9, "stain",   (200, 200, 260, 260)),
    ]

    # 모델 예측 박스 (conf 내림차순: (score, class, bbox))
    preds = [
        (0.95, "scratch", (12, 11, 49, 51)),    # TP (GT 0)
        (0.91, "dent",    (202, 12, 258, 68)),  # TP (GT 2)
        (0.88, "stain",   (102, 101, 158, 159)),# TP (GT 4)
        (0.85, "dent",    (121, 201, 179, 259)),# TP (GT 8)
        (0.82, "stain",   (201, 201, 259, 259)),# TP (GT 9)
        (0.79, "scratch", (15, 12, 52, 52)),    # Duplicate (GT 0 이미 매칭됨, NMS 부족)
        (0.76, "scratch", (118, 10, 158, 50)),  # Loc error (GT 1, IoU=0.38 < 0.5)
        (0.72, "stain",   (12, 102, 68, 158)),  # Cls error (GT 3은 dent인데 stain으로 오분류, IoU=0.87)
        (0.68, "dent",    (218, 100, 278, 160)),# Both(Cls+Loc) (GT 5, IoU=0.45, 클래스도 틀림)
        (0.61, "scratch", (300, 300, 340, 340)),# Background FP (정답과 IoU=0)
        # GT 6, GT 7 (소형 불량 2개)은 아예 예측 없음 -> Miss!
    ]

    matched_gt = set()
    counts = {"TP": 0, "Cls": 0, "Loc": 0, "Both(Cls+Loc)": 0, "Dup": 0, "Bkg": 0, "Miss": 0}

    for score, pcls, pbox in preds:
        best_iou, best_gt = 0.0, None
        for gid, gcls, gbox in gts:
            iou = compute_iou(pbox, gbox)
            if iou > best_iou:
                best_iou, best_gt = iou, (gid, gcls, gbox)

        if best_iou < 0.1:
            counts["Bkg"] += 1
        else:
            gid, gcls, _ = best_gt
            if best_iou >= 0.5:
                if pcls == gcls:
                    if gid not in matched_gt:
                        matched_gt.add(gid)
                        counts["TP"] += 1
                    else:
                        counts["Dup"] += 1
                else:
                    counts["Cls"] += 1
            else:  # 0.1 <= IoU < 0.5
                if pcls == gcls:
                    counts["Loc"] += 1
                else:
                    counts["Both(Cls+Loc)"] += 1

    # 매칭 안 된 GT 중 어떤 예측도 IoU>=0.1로 못 건드린 것이 순수 Miss
    touched = set()
    for _, _, pbox in preds:
        for gid, _, gbox in gts:
            if compute_iou(pbox, gbox) >= 0.1:
                touched.add(gid)
    counts["Miss"] = len(gts) - len(touched)

    precision = counts["TP"] / len(preds)
    recall = counts["TP"] / len(gts)
    print("=== CV 객체 탐지 TIDE 6종 오류 분해 (GT 10개, 예측 10개, IoU>=0.5) ===")
    print(f"Precision@0.5 = {precision*100:.1f}%, Recall@0.5 = {recall*100:.1f}%")
    for k, v in counts.items():
        print(f"  {k:<15}: {v}건")


if __name__ == "__main__":
    main()
