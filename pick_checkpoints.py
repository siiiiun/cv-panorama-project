"""
pick_checkpoints.py — 2.3절 체크 포인트(Check points) 수동 입력 보조 도구

사용법:
  python pick_checkpoints.py --frames set1_frames --out checkpoints.json

창이 열리면 왼쪽 이미지(frame_i)에서 물리적 특징점(창문 모서리, 표지판 등)을 1번 클릭하고,
이어서 오른쪽 이미지(frame_{i+1})에서 같은 지점을 1번 클릭합니다.
한 쌍당 5쌍(총 10번 클릭)을 완료하면 자동으로 다음 프레임 쌍으로 넘어갑니다.
"""

import os
import json
import glob
import argparse
import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default="set1_frames")
    p.add_argument("--out", default="checkpoints.json")
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(args.frames, "frame_*.jpg")) +
                   glob.glob(os.path.join(args.frames, "frame_*.png")))
    if len(paths) < 2:
        raise FileNotFoundError("최소 2장 이상의 프레임이 필요합니다.")

    checkpoints = {}

    for i in range(len(paths) - 1):
        img_a = cv2.imread(paths[i])
        img_b = cv2.imread(paths[i + 1])
        h, w = img_a.shape[:2]

        # 두 이미지를 나란히 붙여 화면에 표시
        canvas = np.hstack([img_a, img_b])
        pair_key = f"{i}-{i+1}"
        pts = []
        temp_pt = []

        def on_mouse(event, x, y, flags, param):
            nonlocal temp_pt
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(temp_pt) == 0 and x < w:
                    temp_pt = [float(x), float(y)]
                    cv2.circle(canvas, (x, y), 5, (0, 255, 0), -1)
                    cv2.imshow(f"Pick 5 pairs: {pair_key}", canvas)
                elif len(temp_pt) == 2 and x >= w:
                    pts.append([temp_pt[0], temp_pt[1], float(x - w), float(y)])
                    temp_pt = []
                    cv2.circle(canvas, (x, y), 5, (0, 0, 255), -1)
                    cv2.imshow(f"Pick 5 pairs: {pair_key}", canvas)

        cv2.namedWindow(f"Pick 5 pairs: {pair_key}", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(f"Pick 5 pairs: {pair_key}", on_mouse)
        cv2.imshow(f"Pick 5 pairs: {pair_key}", canvas)

        print(f"[{pair_key}] 왼쪽에서 점 선택 -> 오른쪽에서 같은 점 선택을 5번 반복하세요.")
        while len(pts) < 5:
            if cv2.waitKey(50) & 0xFF == 27:  # ESC 누르면 종료
                break
        cv2.destroyAllWindows()
        checkpoints[pair_key] = pts

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(checkpoints, f, indent=2)
    print(f"체크 포인트 저장 완료: {args.out}")


if __name__ == "__main__":
    main()
