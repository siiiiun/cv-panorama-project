"""
pipeline.py — 2.2 파이프라인 구축
NumPy로 구현. 인접한 모든 프레임 쌍에 대해 호모그래피를 추정한 뒤, 모든 프레임을 하나의 좌표계로 통합
"""

import numpy as np
import cv2


# 0. 기본 유틸리티 함수 (가우시안 필터, 컨볼루션, 이미지 그레이스케일 변환)

def to_gray_float(img):
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return gray.astype(np.float64) / 255.0


def gaussian_kernel_1d(sigma):
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / np.sum(kernel)  # 합이 1이 되도록 정규화
    return kernel


def gaussian_blur(img, sigma):
    if sigma <= 0:
        return img.copy()

    k = gaussian_kernel_1d(sigma)
    r = len(k) // 2

    padded_x = np.pad(img, ((0, 0), (r, r)), mode="edge")
    temp = np.zeros_like(img, dtype=np.float64)
    for i, weight in enumerate(k):
        temp += weight * padded_x[:, i:i + img.shape[1]]

    padded_y = np.pad(temp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(img, dtype=np.float64)
    for i, weight in enumerate(k):
        out += weight * padded_y[i:i + img.shape[0], :]

    return out


def compute_gradients(img):
    padded = np.pad(img, ((1, 1), (1, 1)), mode="edge")
    ix = (padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5
    iy = (padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5
    return ix, iy


# 1. 특징점 검출 (Detection): Harris 코너 검출기 & SIFT 특징점 검출기

def detect_harris(gray, k=0.04, window_sigma=1.5, thresh_ratio=0.01, nms_radius=5, max_points=1000):
    gray_f = to_gray_float(gray)

    ix, iy = compute_gradients(gray_f)

    ixx = gaussian_blur(ix * ix, window_sigma)
    iyy = gaussian_blur(iy * iy, window_sigma)
    ixy = gaussian_blur(ix * iy, window_sigma)

    det_m = ixx * iyy - ixy * ixy
    trace_m = ixx + iyy
    response = det_m - k * (trace_m ** 2)

    threshold = thresh_ratio * np.max(response)
    h, w = response.shape
    keypoints = []

    for y in range(nms_radius, h - nms_radius):
        for x in range(nms_radius, w - nms_radius):
            val = response[y, x]
            if val <= threshold:
                continue
            patch = response[y - nms_radius:y + nms_radius + 1,
                             x - nms_radius:x + nms_radius + 1]
            if val == np.max(patch):
                keypoints.append((x, y, val))

    keypoints.sort(key=lambda item: item[2], reverse=True)
    keypoints = keypoints[:max_points]

    if len(keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    xy = np.array([[kp[0], kp[1]] for kp in keypoints], dtype=np.float64)
    return xy


def detect_sift(gray, num_octaves=3, scales_per_octave=3, base_sigma=1.6,
                contrast_thresh=0.03, edge_thresh=10.0, max_points=1500):
    gray_f = to_gray_float(gray)

    num_gauss_images = scales_per_octave + 3
    k = 2.0 ** (1.0 / scales_per_octave)

    all_keypoints = []

    current_img = gray_f.copy()

    for octave in range(num_octaves):
        gauss_imgs = []
        sigmas = []
        for s_idx in range(num_gauss_images):
            sigma_total = base_sigma * (k ** s_idx)
            sigmas.append(sigma_total)
            if s_idx == 0:
                if octave == 0:
                    gauss_imgs.append(gaussian_blur(current_img, base_sigma))
                else:
                    gauss_imgs.append(current_img)
            else:
                sigma_prev = base_sigma * (k ** (s_idx - 1))
                sigma_diff = np.sqrt(max(1e-6, sigma_total ** 2 - sigma_prev ** 2))
                gauss_imgs.append(gaussian_blur(gauss_imgs[-1], sigma_diff))

        dogs = [gauss_imgs[i + 1] - gauss_imgs[i] for i in range(len(gauss_imgs) - 1)]

        h, w = dogs[0].shape
        scale_factor = 2 ** octave

        r_thresh = ((edge_thresh + 1.0) ** 2) / edge_thresh

        for s_idx in range(1, len(dogs) - 1):
            prev_dog = dogs[s_idx - 1]
            curr_dog = dogs[s_idx]
            next_dog = dogs[s_idx + 1]

            cand_ys, cand_xs = np.where(np.abs(curr_dog) > contrast_thresh)

            for y, x in zip(cand_ys, cand_xs):
                if y < 2 or y >= h - 2 or x < 2 or x >= w - 2:
                    continue

                val = curr_dog[y, x]
                cube = np.stack([
                    prev_dog[y - 1:y + 2, x - 1:x + 2],
                    curr_dog[y - 1:y + 2, x - 1:x + 2],
                    next_dog[y - 1:y + 2, x - 1:x + 2]
                ], axis=0)

                if val > 0:
                    if val != np.max(cube):
                        continue
                else:
                    if val != np.min(cube):
                        continue

                dxx = curr_dog[y, x + 1] + curr_dog[y, x - 1] - 2.0 * val
                dyy = curr_dog[y + 1, x] + curr_dog[y - 1, x] - 2.0 * val
                dxy = 0.25 * (curr_dog[y + 1, x + 1] - curr_dog[y + 1, x - 1]
                              - curr_dog[y - 1, x + 1] + curr_dog[y - 1, x - 1])
                tr = dxx + dyy
                det = dxx * dyy - dxy * dxy
                if det <= 0 or (tr * tr) / det >= r_thresh:
                    continue

                orig_x = x * scale_factor
                orig_y = y * scale_factor
                orig_sigma = sigmas[s_idx] * scale_factor
                all_keypoints.append((orig_x, orig_y, orig_sigma, abs(val)))

        base_next = gauss_imgs[scales_per_octave]
        current_img = base_next[::2, ::2]

    all_keypoints.sort(key=lambda item: item[3], reverse=True)
    all_keypoints = all_keypoints[:max_points]

    if len(all_keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    xy = np.array([[kp[0], kp[1]] for kp in all_keypoints], dtype=np.float64)
    kp_scales = np.array([kp[2] for kp in all_keypoints], dtype=np.float64)
    return xy, kp_scales


# 2. 특징점 기술 (Description): SIFT 기술자

def compute_sift_descriptors(gray, keypoints, kp_scales=None,
                             use_orientation=True,
                             use_gaussian_window=False,
                             use_clip_renorm=False,
                             use_rootsift=False):
    """
    E1b 실험 개선 옵션
      - use_gaussian_window: 16x16 윈도우 내 픽셀에 중심 거리 기반 가우시안 가중치 부여
      - use_clip_renorm: 0.2 이상인 값을 0.2로 자른(clipping) 뒤 다시 L2 정규화 (조명 변화 강인성)
      - use_rootsift: L1 정규화 후 제곱근(sqrt) 적용 (RootSIFT, Arandjelovic & Zisserman 2012)
      - use_orientation: False로 두면 회전 불변성 제거 (비교용)
    """
    if len(keypoints) == 0:
        return np.zeros((0, 128), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)

    gray_f = to_gray_float(gray)
    h, w = gray_f.shape

    ix, iy = compute_gradients(gray_f)
    mag = np.sqrt(ix ** 2 + iy ** 2)
    ori = (np.degrees(np.arctan2(iy, ix)) + 360.0) % 360.0

    if use_gaussian_window:
        yy, xx = np.mgrid[-7.5:8.5, -7.5:8.5]
        gauss_win = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * (8.0 ** 2)))
    else:
        gauss_win = np.ones((16, 16), dtype=np.float64)

    descriptors = []
    valid_indices = []

    for idx, (kx, ky) in enumerate(keypoints):
        cx, cy = int(round(kx)), int(round(ky))

        if cx < 12 or cx >= w - 12 or cy < 12 or cy >= h - 12:
            continue

        if use_orientation:
            hist_36 = np.zeros(36, dtype=np.float64)
            patch_mag = mag[cy - 8:cy + 8, cx - 8:cx + 8]
            patch_ori = ori[cy - 8:cy + 8, cx - 8:cx + 8]

            bins = (patch_ori / 10.0).astype(int) % 36
            for b_val, m_val in zip(bins.ravel(), patch_mag.ravel()):
                hist_36[b_val] += m_val

            dominant_bin = int(np.argmax(hist_36))
            dominant_angle = dominant_bin * 10.0 + 5.0
        else:
            dominant_angle = 0.0

        theta = np.radians(dominant_angle)
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        desc = np.zeros((4, 4, 8), dtype=np.float64)

        for row in range(16):
            u = row - 7.5
            cell_y = row // 4
            for col in range(16):
                v = col - 7.5
                cell_x = col // 4

                rx = int(round(kx + (v * cos_t - u * sin_t)))
                ry = int(round(ky + (v * sin_t + u * cos_t)))

                if rx < 0 or rx >= w or ry < 0 or ry >= h:
                    continue

                rel_ori = (ori[ry, rx] - dominant_angle + 360.0) % 360.0
                ori_bin = int(rel_ori / 45.0) % 8

                weight = mag[ry, rx] * gauss_win[row, col]
                desc[cell_y, cell_x, ori_bin] += weight

        vec = desc.ravel()

        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            continue
        vec = vec / norm

        if use_clip_renorm:
            vec = np.minimum(vec, 0.2)
            norm2 = np.linalg.norm(vec)
            if norm2 > 1e-8:
                vec = vec / norm2

        if use_rootsift:
            l1 = np.sum(np.abs(vec))
            if l1 > 1e-8:
                vec = np.sqrt(np.maximum(0.0, vec / l1))

        descriptors.append(vec)
        valid_indices.append(idx)

    if len(descriptors) == 0:
        return np.zeros((0, 128), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)

    return np.array(descriptors, dtype=np.float64), keypoints[valid_indices]


# 3. 특징점 매칭 (Matching): 최근접 이웃 + 비율 테스트 (Ratio Test)

def match_features(desc_a, desc_b, ratio=0.75):
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), dtype=np.int64)

    a_sq = np.sum(desc_a ** 2, axis=1, keepdims=True)
    b_sq = np.sum(desc_b ** 2, axis=1, keepdims=True).T
    dist_sq = np.maximum(0.0, a_sq + b_sq - 2.0 * (desc_a @ desc_b.T))
    dists = np.sqrt(dist_sq)

    matches = []
    for i in range(len(desc_a)):
        sorted_idx = np.argsort(dists[i])
        best_j = sorted_idx[0]
        second_j = sorted_idx[1]

        d1 = dists[i, best_j]
        d2 = dists[i, second_j]

        if ratio is None:
            matches.append((i, best_j))
        else:
            if d2 > 1e-8 and d1 < ratio * d2:
                matches.append((i, best_j))

    if len(matches) == 0:
        return np.zeros((0, 2), dtype=np.int64)

    return np.array(matches, dtype=np.int64)


# 4. 호모그래피 추정 (Homography): 좌표 정규화 + DLT (Ah=0) + RANSAC

def normalize_points(pts):
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    mean_dist = np.mean(np.sqrt(np.sum(shifted ** 2, axis=1)))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-8)

    T = np.array([
        [scale, 0.0, -scale * mean[0]],
        [0.0, scale, -scale * mean[1]],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    norm_pts = (T @ pts_h.T).T[:, :2]
    return norm_pts, T


def compute_homography_dlt(pts_a, pts_b, normalize=True):
    if normalize:
        pa, Ta = normalize_points(pts_a)
        pb, Tb = normalize_points(pts_b)
    else:
        pa, pb = pts_a, pts_b

    n = len(pa)
    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = pa[i, 0], pa[i, 1]
        xp, yp = pb[i, 0], pb[i, 1]
        A[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, x * xp, y * xp, xp]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, x * yp, y * yp, yp]

    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)

    if normalize:
        H = np.linalg.inv(Tb) @ H @ Ta

    if abs(H[2, 2]) > 1e-8:
        H = H / H[2, 2]
    return H


def apply_homography(H, pts):
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    proj = (H @ pts_h.T).T
    w = proj[:, 2:3]
    w = np.where(np.abs(w) < 1e-8, 1e-8, w)
    return proj[:, :2] / w


def ransac_homography(xy_a, xy_b, matches, num_iters=500, threshold=3.0,
                      refit=True, normalize=True, seed=42):
    if len(matches) < 4:
        return np.eye(3, dtype=np.float64), np.zeros(len(matches), dtype=bool)

    rng = np.random.default_rng(seed)
    pts_a = xy_a[matches[:, 0]]
    pts_b = xy_b[matches[:, 1]]

    best_H = np.eye(3, dtype=np.float64)
    best_inliers = np.zeros(len(matches), dtype=bool)
    best_count = -1

    for _ in range(num_iters):
        sample_idx = rng.choice(len(matches), size=4, replace=False)
        H_cand = compute_homography_dlt(pts_a[sample_idx], pts_b[sample_idx], normalize=normalize)

        projected = apply_homography(H_cand, pts_a)
        errors = np.linalg.norm(projected - pts_b, axis=1)
        inliers = errors < threshold
        count = int(np.sum(inliers))

        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_H = H_cand

    if refit and best_count >= 4:
        best_H = compute_homography_dlt(pts_a[best_inliers], pts_b[best_inliers], normalize=normalize)

    return best_H, best_inliers

# 5. 체이닝 (Chaining): 기준 프레임 좌표계로 모든 호모그래피 통합

def chain_homographies(pairwise_H, ref_idx):
    num_frames = len(pairwise_H) + 1
    H_to_ref = [None] * num_frames
    H_to_ref[ref_idx] = np.eye(3, dtype=np.float64)

    for k in range(ref_idx - 1, -1, -1):
        H = H_to_ref[k + 1] @ pairwise_H[k]
        H_to_ref[k] = H / H[2, 2]

    for k in range(ref_idx + 1, num_frames):
        H_inv = np.linalg.inv(pairwise_H[k - 1])
        H = H_to_ref[k - 1] @ H_inv
        H_to_ref[k] = H / H[2, 2]

    return H_to_ref


# 6. 워핑 (Warping): 순방향 워핑 vs 역방향 워핑

def compute_canvas_bounds(images, H_list):
    all_corners = []
    for img, H in zip(images, H_list):
        h, w = img.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
        warped_corners = apply_homography(H, corners)
        all_corners.append(warped_corners)

    all_corners = np.vstack(all_corners)
    min_x, min_y = np.floor(np.min(all_corners, axis=0)).astype(int)
    max_x, max_y = np.ceil(np.max(all_corners, axis=0)).astype(int)

    canvas_w = min(6000, max(1, max_x - min_x + 1))
    canvas_h = min(4000, max(1, max_y - min_y + 1))

    T_offset = np.array([
        [1.0, 0.0, -min_x],
        [0.0, 1.0, -min_y],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    return (canvas_h, canvas_w), T_offset


def warp_forward(img, H, out_shape):
    h, w = img.shape[:2]
    out_h, out_w = out_shape
    out_img = np.zeros((out_h, out_w, 3), dtype=np.float64)
    mask = np.zeros((out_h, out_w), dtype=bool)

    ys, xs = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    dst = apply_homography(H, pts)

    dst_x = np.round(dst[:, 0]).astype(int)
    dst_y = np.round(dst[:, 1]).astype(int)

    valid = (dst_x >= 0) & (dst_x < out_w) & (dst_y >= 0) & (dst_y < out_h)
    out_img[dst_y[valid], dst_x[valid]] = img[pts[valid, 1].astype(int), pts[valid, 0].astype(int)]
    mask[dst_y[valid], dst_x[valid]] = True

    return out_img.astype(np.uint8), mask


def warp_inverse(img, H, out_shape, method="bilinear"):
    h, w = img.shape[:2]
    out_h, out_w = out_shape
    H_inv = np.linalg.inv(H)

    ys, xs = np.mgrid[0:out_h, 0:out_w]
    ones = np.ones_like(xs, dtype=np.float64)
    grid = np.stack([xs, ys, ones], axis=0).reshape(3, -1)

    src = H_inv @ grid
    src_w = np.where(np.abs(src[2]) < 1e-8, 1e-8, src[2])
    src_x = (src[0] / src_w).reshape(out_h, out_w)
    src_y = (src[1] / src_w).reshape(out_h, out_w)

    out_img = np.zeros((out_h, out_w, 3), dtype=np.float64)

    if method == "nearest":
        ix = np.round(src_x).astype(int)
        iy = np.round(src_y).astype(int)
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        out_img[valid] = img[iy[valid], ix[valid]]
        return out_img.astype(np.uint8), valid

    x0 = np.floor(src_x).astype(int)
    y0 = np.floor(src_y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1

    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)

    dx = (src_x - x0)[valid][..., None]
    dy = (src_y - y0)[valid][..., None]

    Ia = img[y0[valid], x0[valid]].astype(np.float64)
    Ib = img[y0[valid], x1[valid]].astype(np.float64)
    Ic = img[y1[valid], x0[valid]].astype(np.float64)
    Id = img[y1[valid], x1[valid]].astype(np.float64)

    interpolated = (
        (1.0 - dx) * (1.0 - dy) * Ia +
        dx * (1.0 - dy) * Ib +
        (1.0 - dx) * dy * Ic +
        dx * dy * Id
    )
    out_img[valid] = interpolated
    return np.clip(out_img, 0, 255).astype(np.uint8), valid


# 7. 블렌딩 (Blending): 중첩 영역 중앙 기준 선형 알파(alpha) 블렌딩

def blend_images(canvas_img, canvas_mask, new_img, new_mask, band_width=None):
    """
    - band_width == 0: 경계가 뚜렷한 hard seam (중첩 중앙 기준 왼쪽은 I1, 오른쪽은 I2)
    - band_width == 10, 50, 200: 중첩 영역의 x축 중앙을 기준으로 해당 폭(px) 내에서 alpha가 1 -> 0 선형 감소
    - band_width is None: 중첩 영역 전체 너비에 걸쳐 alpha가 1 -> 0 선형 감소
    """
    result = canvas_img.copy().astype(np.float64)
    only_new = new_mask & (~canvas_mask)
    result[only_new] = new_img[only_new]

    overlap = canvas_mask & new_mask
    if not np.any(overlap):
        return result.astype(np.uint8), canvas_mask | new_mask

    _, overlap_xs = np.where(overlap)
    x_min = int(np.min(overlap_xs))
    x_max = int(np.max(overlap_xs))
    x_mid = 0.5 * (x_min + x_max)

    h, w = canvas_img.shape[:2]
    x_grid = np.tile(np.arange(w, dtype=np.float64), (h, 1))

    if band_width == 0:
        alpha = np.where(x_grid <= x_mid, 1.0, 0.0)
    else:
        if band_width is None:
            half_band = max(1.0, 0.5 * (x_max - x_min))
        else:
            half_band = max(0.5, 0.5 * band_width)

        alpha = (x_mid + half_band - x_grid) / (2.0 * half_band)
        alpha = np.clip(alpha, 0.0, 1.0)

    alpha_3ch = alpha[overlap][..., None]
    blended_overlap = alpha_3ch * canvas_img[overlap] + (1.0 - alpha_3ch) * new_img[overlap]
    result[overlap] = blended_overlap

    return np.clip(result, 0, 255).astype(np.uint8), canvas_mask | new_mask
