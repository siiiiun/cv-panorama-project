"""
main.py — 단일 명령줄 플래그로 파이프라인 및 비교 실험(E1a~E9)을 재현하는 실행 파일

사용 예시:
  python main.py --exp E1a --frames set1_frames
  python main.py --exp E3  --frames set1_frames --checkpoints checkpoints.json
  python main.py --exp E8  --frames set1_frames
  python main.py --exp stitch --frames set1_frames --ref middle
"""

import os
import argparse
import cv2
import numpy as np
import pandas as pd

from experiments import (
    load_frames,
    run_e1a,
    run_e1b,
    run_e2,
    run_e3,
    run_e4,
    run_e5,
    run_e6,
    build_panorama,
)


def parse_args():
    p = argparse.ArgumentParser(description="Computer Vision Term Project Runner")
    p.add_argument("--exp", required=True,
                   choices=["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "stitch", "all"],
                   help="실행할 실험 또는 스티칭 작업 선택")
    p.add_argument("--frames", default="set1_frames", help="프레임이 저장된 폴더 경로")
    p.add_argument("--set2-frames", default="set2_frames", help="Set 2 프레임 폴더 경로 (E9용)")
    p.add_argument("--checkpoints", default="checkpoints.json", help="체크 포인트 JSON 경로 (E3용)")
    p.add_argument("--ref", choices=["first", "middle"], default="middle", help="기준 프레임 선택")
    p.add_argument("--out", default="results", help="결과 표/그래프/파노라마 저장 폴더")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    frames, _ = load_frames(args.frames)

    if args.exp in ("E1a", "all"):
        run_e1a(frames, args.out)
    if args.exp in ("E1b", "all"):
        run_e1b(frames, args.out)
    if args.exp in ("E2", "all"):
        run_e2(frames, args.out)
    if args.exp in ("E3", "all"):
        run_e3(frames, args.checkpoints, args.out)
    if args.exp in ("E4", "all"):
        run_e4(frames, args.out)
    if args.exp in ("E5", "all"):
        run_e5(frames, args.out)
    if args.exp in ("E6", "all"):
        run_e6(frames, args.out)

    if args.exp in ("E8", "all"):
        print("[E8] 기준 프레임(first vs middle) 비교 시작...")
        rows = []
        for mode in ["first", "middle"]:
            pano, inliers, H_list, shape = build_panorama(frames, ref_mode=mode)
            cv2.imwrite(os.path.join(args.out, f"E8_pano_{mode}.jpg"), pano)
            rows.append({
                "Reference": mode,
                "Canvas_H": shape[0],
                "Canvas_W": shape[1],
                "MeanInliers": round(float(np.mean(inliers)), 2),
            })
        df_e8 = pd.DataFrame(rows)
        df_e8.to_csv(os.path.join(args.out, "E8_reference.csv"), index=False)
        print(df_e8)

    if args.exp == "E7":
        print("[E7] 현재 프레임 폴더로 파노라마 생성 및 인라이어 기록 (5/15/30/60 간격 폴더별로 실행하세요)...")
        pano, inliers, _, shape = build_panorama(frames, ref_mode=args.ref)
        folder_tag = os.path.basename(os.path.normpath(args.frames))
        cv2.imwrite(os.path.join(args.out, f"E7_pano_{folder_tag}.jpg"), pano)
        print(f"  폴더={folder_tag}, 캔버스={shape}, 쌍별 인라이어={inliers}")

    if args.exp == "E9":
        print("[E9] Set 2 (시차 발생 영상) 파이프라인 실행...")
        frames_s2, _ = load_frames(args.set2_frames)
        pano2, inliers2, _, shape2 = build_panorama(frames_s2, ref_mode=args.ref)
        cv2.imwrite(os.path.join(args.out, "E9_set2_pano.jpg"), pano2)
        print(f"  Set 2 캔버스={shape2}, 쌍별 인라이어={inliers2}")

    if args.exp == "stitch":
        print(f"[Stitch] 전체 파노라마 생성 (기준 프레임: {args.ref})...")
        pano, inliers, _, shape = build_panorama(frames, ref_mode=args.ref)
        out_path = os.path.join(args.out, f"panorama_{args.ref}.jpg")
        cv2.imwrite(out_path, pano)
        print(f"  저장 완료: {out_path} (크기: {shape}, 쌍별 인라이어: {inliers})")


if __name__ == "__main__":
    main()
