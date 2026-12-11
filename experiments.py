"""
experiments.py — 텀 프로젝트 2.3절 비교 실험 (E1a ~ E9) 자동 실행 및 표/그래프 생성
"""

import os
import json
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pipeline import (
    detect_harris,
    detect_sift,
    compute_sift_descriptors,
    match_features,
    ransac_homography,
    apply_homography,
    chain_homographies,
    compute_canvas_bounds,
    warp_forward,
    warp_inverse,
    blend_images,
)
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES


def load_frames(frames_dir):
    """폴더 내의 frame_*.jpg 또는 frame_*.png 이미지들을 순서대로 불러옵니다."""
    paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.jpg")) +
                   glob.glob(os.path.join(frames_dir, "frame_*.png")))
    if len(paths) < 2:
        raise FileNotFoundError(f"{frames_dir}에서 최소 2장 이상의 프레임을 찾지 못했습니다.")
    frames = [cv2.imread(p) for p in paths]
    return frames, paths


def load_checkpoints(json_path):
    """체크 포인트 JSON 파일을 불러옵니다."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_reprojection_error(H, pairs):
    """체크 포인트 쌍 [[x, y, x', y'], ...]에 대한 평균 재투영 오차(px)를 계산합니다."""
    arr = np.asarray(pairs, dtype=np.float64)
    pts_a = arr[:, :2]
    pts_b = arr[:, 2:]
    proj = apply_homography(H, pts_a)
    return float(np.mean(np.linalg.norm(proj - pts_b, axis=1)))


# ==============================================================================
# E1a: Harris vs SIFT 검출기 비교 (인접 프레임 및 1.5x, 2x, 3x 축소 쌍)
# ==============================================================================
def run_e1a(frames, out_dir):
    print("[E1a] Harris vs SIFT 검출기 비교 시작...")
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)

    rows = []
    # 1) 축소 복사본 쌍 (test_pairs.py 활용)
    for factor in FACTORS:
        small, T = downscaled_copy(gray0, factor)
        for det_name in ["Harris", "SIFT"]:
            if det_name == "Harris":
                kp_a = detect_harris(gray0)
                kp_b = detect_harris(small)
            else:
                kp_a, _ = detect_sift(gray0)
                kp_b, _ = detect_sift(small)

            desc_a, kp_a = compute_sift_descriptors(gray0, kp_a)
            desc_b, kp_b = compute_sift_descriptors(small, kp_b)
            matches = match_features(desc_a, desc_b, ratio=0.75)
            ok = correct_matches(kp_a, kp_b, matches, T, tol=3.0)
            rows.append({
                "Pair": f"Downscale {factor}x",
                "Detector": det_name,
                "Matches": len(matches),
                "Correct": int(ok.sum()),
                "Precision": round(float(ok.mean()) if len(ok) > 0 else 0.0, 4),
            })

    # 2) 인접 프레임 쌍 (0-1)
    for det_name in ["Harris", "SIFT"]:
        kp_a = detect_harris(gray0) if det_name == "Harris" else detect_sift(gray0)[0]
        kp_b = detect_harris(gray1) if det_name == "Harris" else detect_sift(gray1)[0]
        desc_a, kp_a = compute_sift_descriptors(gray0, kp_a)
        desc_b, kp_b = compute_sift_descriptors(gray1, kp_b)
        matches = match_features(desc_a, desc_b, ratio=0.75)
        _, inliers = ransac_homography(kp_a, kp_b, matches)
        rows.append({
            "Pair": "Adjacent 0-1",
            "Detector": det_name,
            "Matches": len(matches),
            "Correct": int(inliers.sum()),
            "Precision": round(float(inliers.mean()) if len(inliers) > 0 else 0.0, 4),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "E1a_detector.csv"), index=False)

    # 그래프 저장
    pivot = df.pivot(index="Pair", columns="Detector", values="Correct")
    ax = pivot.plot(kind="bar", figsize=(7, 4), rot=15)
    ax.set_title("E1a: Harris vs SIFT Correct Matches")
    ax.set_ylabel("Correct Matches (Count)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "E1a_detector.png"), dpi=200)
    plt.close()
    print(df)


# ==============================================================================
# E1b: SIFT 기술자 개선 실험 (축소 + 15, 30, 90도 회전 쌍, Ablation Study)
# ==============================================================================
def run_e1b(frames, out_dir):
    print("[E1b] SIFT 기술자 개선 및 Ablation 실험 시작...")
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    kp0, _ = detect_sift(gray0)

    # 비교할 기술자 설정들 (단계를 하나씩 추가하고, 마지막 버전에서 하나씩 제거)
    configs = [
        ("1_Lecture_Baseline", dict(use_gaussian_window=False, use_clip_renorm=False, use_rootsift=False)),
        ("2_+GaussianWindow", dict(use_gaussian_window=True, use_clip_renorm=False, use_rootsift=False)),
        ("3_+ClipRenorm(0.2)", dict(use_gaussian_window=True, use_clip_renorm=True, use_rootsift=False)),
        ("4_Final(+RootSIFT)", dict(use_gaussian_window=True, use_clip_renorm=True, use_rootsift=True)),
        ("5_Ablation_no_Gauss", dict(use_gaussian_window=False, use_clip_renorm=True, use_rootsift=True)),
        ("6_Ablation_no_Clip", dict(use_gaussian_window=True, use_clip_renorm=False, use_rootsift=True)),
    ]

    test_cases = [(f"Scale {f}x", downscaled_copy(gray0, f)) for f in FACTORS] + \
                 [(f"Rot {a}deg", rotated_copy(gray0, a)) for a in ANGLES]

    rows = []
    for cfg_name, kwargs in configs:
        desc_a, valid_kp_a = compute_sift_descriptors(gray0, kp0, **kwargs)
        for case_name, (copy_img, T) in test_cases:
            kp_b, _ = detect_sift(copy_img)
            desc_b, valid_kp_b = compute_sift_descriptors(copy_img, kp_b, **kwargs)
            matches = match_features(desc_a, desc_b, ratio=0.75)
            ok = correct_matches(valid_kp_a, valid_kp_b, matches, T, tol=3.0)
            rows.append({
                "Version": cfg_name,
                "TestCase": case_name,
                "Matches": len(matches),
                "Correct": int(ok.sum()),
                "Precision": round(float(ok.mean()) if len(ok) > 0 else 0.0, 4),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "E1b_sift_improve.csv"), index=False)

    summary = df.groupby("Version")[["Correct", "Precision"]].mean()
    ax = summary["Precision"].plot(kind="bar", figsize=(8, 4), rot=20, color="#2563eb")
    ax.set_title("E1b: Average Precision by SIFT Improvement Version")
    ax.set_ylabel("Mean Precision")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "E1b_sift_improve.png"), dpi=200)
    plt.close()
    print(summary)


# ==============================================================================
# E2: Ratio Test 임계값 비교 (off / 0.6 / 0.75 / 0.9)
# ==============================================================================
def run_e2(frames, out_dir):
    print("[E2] Ratio Test 비교 시작...")
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
    kp0, _ = detect_sift(gray0)
    kp1, _ = detect_sift(gray1)
    desc0, kp0 = compute_sift_descriptors(gray0, kp0, use_gaussian_window=True, use_clip_renorm=True)
    desc1, kp1 = compute_sift_descriptors(gray1, kp1, use_gaussian_window=True, use_clip_renorm=True)

    rows = []
    for ratio in [None, 0.6, 0.75, 0.9]:
        matches = match_features(desc0, desc1, ratio=ratio)
        _, inliers = ransac_homography(kp0, kp1, matches, num_iters=500, threshold=3.0)
        p = float(inliers.mean()) if len(inliers) > 0 else 0.01
        # 이론적 RANSAC 필요 반복 횟수 N = log(1 - 0.99) / log(1 - p^4)
        p4 = max(1e-6, p ** 4)
        needed_iters = int(np.ceil(np.log(1.0 - 0.99) / np.log(1.0 - min(0.9999, p4))))
        rows.append({
            "Ratio": "off" if ratio is None else str(ratio),
            "Matches": len(matches),
            "Inliers": int(inliers.sum()),
            "InlierRatio": round(p, 4),
            "RANSAC_Iters_99pct": needed_iters,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "E2_ratio_test.csv"), index=False)

    ax = df.plot(x="Ratio", y="InlierRatio", kind="bar", figsize=(6, 4), legend=False, rot=0)
    ax.set_title("E2: Inlier Ratio by Ratio Test Threshold")
    ax.set_ylabel("Inlier Ratio")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "E2_ratio_test.png"), dpi=200)
    plt.close()
    print(df)


# ==============================================================================
# E3: 호모그래피 추정 비교 (4-점 vs 전체 인라이어 재적합, 좌표 정규화 유/무)
# ==============================================================================
def run_e3(frames, checkpoints_path, out_dir):
    print("[E3] 호모그래피(4-pt vs Refit, Normalization 유/무) 비교 시작...")
    if not os.path.exists(checkpoints_path):
        print(f"  [주의] {checkpoints_path} 파일이 없어 E3를 건너뜁니다. pick_checkpoints.py를 먼저 실행하세요.")
        return

    ckpts = load_checkpoints(checkpoints_path)
    rows = []

    for i in range(len(frames) - 1):
        pair_key = f"{i}-{i+1}"
        if pair_key not in ckpts:
            continue

        gray_a = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        kp_a, _ = detect_sift(gray_a)
        kp_b, _ = detect_sift(gray_b)
        desc_a, kp_a = compute_sift_descriptors(gray_a, kp_a, use_gaussian_window=True, use_clip_renorm=True)
        desc_b, kp_b = compute_sift_descriptors(gray_b, kp_b, use_gaussian_window=True, use_clip_renorm=True)
        matches = match_features(desc_a, desc_b, ratio=0.75)

        for refit in [False, True]:
            for norm in [False, True]:
                H, _ = ransac_homography(kp_a, kp_b, matches, refit=refit, normalize=norm)
                err = compute_reprojection_error(H, ckpts[pair_key])
                rows.append({
                    "Pair": pair_key,
                    "Model": "Refit_All" if refit else "4pt_RANSAC",
                    "Normalized": norm,
                    "ReprojError_px": round(err, 3),
                })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "E3_homography.csv"), index=False)

    if len(df) > 0:
        summary = df.groupby(["Model", "Normalized"])["ReprojError_px"].mean().unstack()
        ax = summary.plot(kind="bar", figsize=(6, 4), rot=0)
        ax.set_title("E3: Mean Reprojection Error on Check Points (px)")
        ax.set_ylabel("Error (px)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "E3_homography.png"), dpi=200)
        plt.close()
        print(summary)


# ==============================================================================
# E4: RANSAC 반복 횟수(20/100/500) 및 임계값 tau(1/3/10 px) 10회 실행 분산
# ==============================================================================
def run_e4(frames, out_dir):
    print("[E4] RANSAC 반복 횟수 및 임계값(tau) 10회 실행 분산 비교 시작...")
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
    kp0, _ = detect_sift(gray0)
    kp1, _ = detect_sift(gray1)
    desc0, kp0 = compute_sift_descriptors(gray0, kp0, use_gaussian_window=True, use_clip_renorm=True)
    desc1, kp1 = compute_sift_descriptors(gray1, kp1, use_gaussian_window=True, use_clip_renorm=True)
    matches = match_features(desc0, desc1, ratio=0.75)

    rows = []
    for iters in [20, 100, 500]:
        for tau in [1.0, 3.0, 10.0]:
            counts = []
            for run_seed in range(10):
                _, inliers = ransac_homography(kp0, kp1, matches, num_iters=iters,
                                               threshold=tau, seed=run_seed)
                counts.append(int(inliers.sum()))
            rows.append({
                "Iterations": iters,
                "Tau_px": tau,
                "MeanInliers": round(float(np.mean(counts)), 2),
                "Variance": round(float(np.var(counts)), 2),
                "StdDev": round(float(np.std(counts)), 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "E4_ransac.csv"), index=False)

    pivot = df.pivot(index="Iterations", columns="Tau_px", values="MeanInliers")
    ax = pivot.plot(kind="bar", figsize=(7, 4), rot=0)
    ax.set_title("E4: Mean Inliers by RANSAC Iterations and Tau")
    ax.set_ylabel("Mean Inliers (10 runs)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "E4_ransac.png"), dpi=200)
    plt.close()
    print(df)


# ==============================================================================
# E5: 워핑 방식 비교 (순방향 vs 역방향, 최근접 vs 이중선형 -> 구멍 개수)
# ==============================================================================
def run_e5(frames, out_dir):
    print("[E5] 워핑 방식 및 구멍(Hole) 개수 비교 시작...")
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
    kp0, _ = detect_sift(gray0)
    kp1, _ = detect_sift(gray1)
    desc0, kp0 = compute_sift_descriptors(gray0, kp0, use_gaussian_window=True, use_clip_renorm=True)
    desc1, kp1 = compute_sift_descriptors(gray1, kp1, use_gaussian_window=True, use_clip_renorm=True)
    matches = match_features(desc0, desc1, ratio=0.75)
    H, _ = ransac_homography(kp0, kp1, matches)

    shape, T_off = compute_canvas_bounds([frames[0], frames[1]], [H, np.eye(3)])
    H_warp = T_off @ H

    # 순방향 워핑과 역방향 워핑 비교
    fwd_img, fwd_mask = warp_forward(frames[0], H_warp, shape)
    inv_nn_img, inv_nn_mask = warp_inverse(frames[0], H_warp, shape, method="nearest")
    inv_bl_img, inv_bl_mask = warp_inverse(frames[0], H_warp, shape, method="bilinear")

    # 유효한 변환 영역 내부(inv_bl_mask == True)에서 각 방식이 채우지 못한 빈 픽셀(구멍) 수 계산
    rows = [
        {"Method": "Forward", "FilledPixels": int(fwd_mask.sum()),
         "HolesInsideRegion": int((inv_bl_mask & (~fwd_mask)).sum())},
        {"Method": "Inverse_Nearest", "FilledPixels": int(inv_nn_mask.sum()),
         "HolesInsideRegion": int((inv_bl_mask & (~inv_nn_mask)).sum())},
        {"Method": "Inverse_Bilinear", "FilledPixels": int(inv_bl_mask.sum()),
         "HolesInsideRegion": 0},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "E5_warping.csv"), index=False)

    cv2.imwrite(os.path.join(out_dir, "E5_forward.jpg"), fwd_img)
    cv2.imwrite(os.path.join(out_dir, "E5_inverse_nearest.jpg"), inv_nn_img)
    cv2.imwrite(os.path.join(out_dir, "E5_inverse_bilinear.jpg"), inv_bl_img)

    ax = df.plot(x="Method", y="HolesInsideRegion", kind="bar", figsize=(6, 4), legend=False, rot=0)
    ax.set_title("E5: Number of Holes by Warping Method")
    ax.set_ylabel("Holes (pixels)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "E5_warping.png"), dpi=200)
    plt.close()
    print(df)


# ==============================================================================
# E6: 블렌딩 대역 폭 비교 (0 / 10 / 50 / 200 px / 전체)
# ==============================================================================
def run_e6(frames, out_dir):
    print("[E6] 블렌딩 대역 폭 비교 시작...")
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
    kp0, _ = detect_sift(gray0)
    kp1, _ = detect_sift(gray1)
    desc0, kp0 = compute_sift_descriptors(gray0, kp0, use_gaussian_window=True, use_clip_renorm=True)
    desc1, kp1 = compute_sift_descriptors(gray1, kp1, use_gaussian_window=True, use_clip_renorm=True)
    matches = match_features(desc0, desc1, ratio=0.75)
    H, _ = ransac_homography(kp0, kp1, matches)

    shape, T_off = compute_canvas_bounds([frames[0], frames[1]], [H, np.eye(3)])
    img1, mask1 = warp_inverse(frames[0], T_off @ H, shape, method="bilinear")
    img2, mask2 = warp_inverse(frames[1], T_off @ np.eye(3), shape, method="bilinear")

    for bw in [0, 10, 50, 200, None]:
        label = "full" if bw is None else f"{bw}px"
        blended, _ = blend_images(img1, mask1, img2, mask2, band_width=bw)
        cv2.imwrite(os.path.join(out_dir, f"E6_blend_{label}.jpg"), blended)
    print("  [완료] E6 블렌딩 결과 이미지 저장 완료.")


# ==============================================================================
# 전체 파노라마 스티칭 (E7, E8, E9에서도 공통 활용)
# ==============================================================================
def build_panorama(frames, ref_mode="middle"):
    """주어진 프레임 리스트를 하나로 스티칭하고, 쌍별 인라이어 수와 캔버스 크기를 반환합니다."""
    pairwise_H = []
    inlier_counts = []

    for i in range(len(frames) - 1):
        ga = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        ka, _ = detect_sift(ga)
        kb, _ = detect_sift(gb)
        da, ka = compute_sift_descriptors(ga, ka, use_gaussian_window=True, use_clip_renorm=True)
        db, kb = compute_sift_descriptors(gb, kb, use_gaussian_window=True, use_clip_renorm=True)
        matches = match_features(da, db, ratio=0.75)
        H, inliers = ransac_homography(ka, kb, matches)
        pairwise_H.append(H)
        inlier_counts.append(int(inliers.sum()))

    ref_idx = 0 if ref_mode == "first" else len(frames) // 2
    H_to_ref = chain_homographies(pairwise_H, ref_idx)
    shape, T_off = compute_canvas_bounds(frames, H_to_ref)

    canvas = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    canvas_mask = np.zeros(shape, dtype=bool)

    for img, H in zip(frames, H_to_ref):
        warped, mask = warp_inverse(img, T_off @ H, shape, method="bilinear")
        canvas, canvas_mask = blend_images(canvas, canvas_mask, warped, mask, band_width=None)

    return canvas, inlier_counts, H_to_ref, shape
