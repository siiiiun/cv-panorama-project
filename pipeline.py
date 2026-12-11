"""
pipeline.py — 컴퓨터 비전 텀 프로젝트 핵심 파이프라인 구현 (NumPy 기반)

주의 사항:
- 외부 라이브러리는 이미지/비디오 I/O, 색상 변환, 그리기, 선형대수(numpy.linalg)만 사용합니다.
- cv2.findHomography, cv2.warpPerspective, cv2.BFMatcher, cv2.Stitcher 등은 사용하지 않습니다.
- 각 단계는 하나의 함수로 분리되어 있어 실험 코드에서 독립적으로 호출할 수 있습니다.
"""

import numpy as np
import cv2


# ==============================================================================
# 0. 기본 유틸리티 함수 (가우시안 필터, 컨볼루션, 이미지 그레이스케일 변환)
# ==============================================================================

def to_gray_float(img):
    """컬러(BGR) 또는 그레이스케일 이미지를 [0, 1] 범위의 float64 그레이스케일로 변환합니다."""
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return gray.astype(np.float64) / 255.0


def gaussian_kernel_1d(sigma):
    """표준편차 sigma에 맞는 1차원 가우시안 커널을 생성합니다."""
    # 보통 3 * sigma 범위까지 커널 반지름을 잡으면 가우시안 분포의 99.7%를 포함합니다.
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / np.sum(kernel)  # 합이 1이 되도록 정규화
    return kernel


def gaussian_blur(img, sigma):
    """
    1차원 가우시안 커널을 가로, 세로로 두 번 적용(분리 가능 컨볼루션)하여 이미지를 부드럽게 만듭니다.
    2차원 컨볼루션보다 훨씬 빠르며 결과는 동일합니다.
    """
    if sigma <= 0:
        return img.copy()

    k = gaussian_kernel_1d(sigma)
    r = len(k) // 2

    # 1) 가로 방향 컨볼루션 (edge 패딩으로 경계 처리)
    padded_x = np.pad(img, ((0, 0), (r, r)), mode="edge")
    temp = np.zeros_like(img, dtype=np.float64)
    for i, weight in enumerate(k):
        temp += weight * padded_x[:, i:i + img.shape[1]]

    # 2) 세로 방향 컨볼루션
    padded_y = np.pad(temp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(img, dtype=np.float64)
    for i, weight in enumerate(k):
        out += weight * padded_y[i:i + img.shape[0], :]

    return out


def compute_gradients(img):
    """중심 차분(central difference)으로 x방향(Ix), y방향(Iy) 미분(그래디언트)을 구합니다."""
    padded = np.pad(img, ((1, 1), (1, 1)), mode="edge")
    ix = (padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5
    iy = (padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5
    return ix, iy


# ==============================================================================
# 1. 특징점 검출 (Detection): Harris 코너 검출기 & SIFT 특징점 검출기
# ==============================================================================

def detect_harris(gray, k=0.04, window_sigma=1.5, thresh_ratio=0.01, nms_radius=5, max_points=1000):
    """
    고정 스케일 Harris 코너 검출기입니다.
    반환값: (N, 2) 크기의 (x, y) 좌표 배열
    """
    gray_f = to_gray_float(gray)

    # 1단계: 이미지 그래디언트(Ix, Iy) 계산
    ix, iy = compute_gradients(gray_f)

    # 2단계: 구조 텐서(Structure Tensor)의 각 성분 계산 후 가우시안 윈도우 합 적용
    ixx = gaussian_blur(ix * ix, window_sigma)
    iyy = gaussian_blur(iy * iy, window_sigma)
    ixy = gaussian_blur(ix * iy, window_sigma)

    # 3단계: Harris 응답 함수 R = det(M) - k * (trace(M))^2 계산
    det_m = ixx * iyy - ixy * ixy
    trace_m = ixx + iyy
    response = det_m - k * (trace_m ** 2)

    # 4단계: 임계값 필터링 및 비최대 억제 (Non-Maximum Suppression, NMS)
    threshold = thresh_ratio * np.max(response)
    h, w = response.shape
    keypoints = []

    # 가장자리는 제외하고 지역 최댓값 탐색
    for y in range(nms_radius, h - nms_radius):
        for x in range(nms_radius, w - nms_radius):
            val = response[y, x]
            if val <= threshold:
                continue
            patch = response[y - nms_radius:y + nms_radius + 1,
                             x - nms_radius:x + nms_radius + 1]
            if val == np.max(patch):
                keypoints.append((x, y, val))

    # 응답 값이 큰 순서대로 상위 max_points개만 선택
    keypoints.sort(key=lambda item: item[2], reverse=True)
    keypoints = keypoints[:max_points]

    if len(keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    xy = np.array([[kp[0], kp[1]] for kp in keypoints], dtype=np.float64)
    return xy


def detect_sift(gray, num_octaves=3, scales_per_octave=3, base_sigma=1.6,
                contrast_thresh=0.03, edge_thresh=10.0, max_points=1500):
    """
    SIFT 특징점 검출기입니다.
    - 최소 2개 이상의 옥타브에 대해 가우시안 스케일 스페이스를 구축합니다.
    - 인접 스케일 간 차분(DoG)을 구하고, 26-이웃 극값(3x3x3 큐브 내 최대/최소)을 찾습니다.
    - 대비 임계값(contrast threshold) 이하와 엣지 응답(edge response)을 제거합니다.

    반환값:
      xy: (N, 2) 특징점 좌표 (원본 이미지 기준 x, y)
      scales: (N,) 각 특징점이 검출된 스케일 정보 (기술자 계산 시 활용)
    """
    gray_f = to_gray_float(gray)

    # 각 옥타브에는 s + 3개의 가우시안 블러 이미지가 필요함 (DoG는 s + 2개, 극값 탐색은 s개)
    num_gauss_images = scales_per_octave + 3
    k = 2.0 ** (1.0 / scales_per_octave)  # 스케일 배율

    all_keypoints = []  # (x, y, sigma, response) 저장

    current_img = gray_f.copy()

    for octave in range(num_octaves):
        # 1단계: 현재 옥타브의 가우시안 스케일 스페이스 구축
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
                # 이전 블러 이미지에서 추가로 필요한 시그마만큼만 블러 적용
                sigma_prev = base_sigma * (k ** (s_idx - 1))
                sigma_diff = np.sqrt(max(1e-6, sigma_total ** 2 - sigma_prev ** 2))
                gauss_imgs.append(gaussian_blur(gauss_imgs[-1], sigma_diff))

        # 2단계: DoG (Difference of Gaussians) 계산
        dogs = [gauss_imgs[i + 1] - gauss_imgs[i] for i in range(len(gauss_imgs) - 1)]

        # 3단계: 26-이웃 극값 탐색 (위/아래 스케일 9개씩 + 현재 스케일 주변 8개 = 총 26개)
        h, w = dogs[0].shape
        scale_factor = 2 ** octave  # 원본 이미지 좌표로 환산하기 위한 배율

        # 엣지 제거 기준값: (r + 1)^2 / r
        r_thresh = ((edge_thresh + 1.0) ** 2) / edge_thresh

        for s_idx in range(1, len(dogs) - 1):
            prev_dog = dogs[s_idx - 1]
            curr_dog = dogs[s_idx]
            next_dog = dogs[s_idx + 1]

            # 대비 임계값보다 절대값이 큰 후보만 먼저 추림 (속도 향상)
            cand_ys, cand_xs = np.where(np.abs(curr_dog) > contrast_thresh)

            for y, x in zip(cand_ys, cand_xs):
                # 이미지 경계 2픽셀 이내 제외
                if y < 2 or y >= h - 2 or x < 2 or x >= w - 2:
                    continue

                val = curr_dog[y, x]
                # 3x3x3 주변 영역 추출
                cube = np.stack([
                    prev_dog[y - 1:y + 2, x - 1:x + 2],
                    curr_dog[y - 1:y + 2, x - 1:x + 2],
                    next_dog[y - 1:y + 2, x - 1:x + 2]
                ], axis=0)

                # 중앙(1, 1, 1)이 27개 중 유일한 최댓값 또는 최솟값인지 확인
                if val > 0:
                    if val != np.max(cube):
                        continue
                else:
                    if val != np.min(cube):
                        continue

                # 간단한 엣지 응답 제거 (헤시안 행렬의 고유값 비율 검사)
                dxx = curr_dog[y, x + 1] + curr_dog[y, x - 1] - 2.0 * val
                dyy = curr_dog[y + 1, x] + curr_dog[y - 1, x] - 2.0 * val
                dxy = 0.25 * (curr_dog[y + 1, x + 1] - curr_dog[y + 1, x - 1]
                              - curr_dog[y - 1, x + 1] + curr_dog[y - 1, x - 1])
                tr = dxx + dyy
                det = dxx * dyy - dxy * dxy
                if det <= 0 or (tr * tr) / det >= r_thresh:
                    continue

                # 원본 이미지 좌표로 환산하여 저장
                orig_x = x * scale_factor
                orig_y = y * scale_factor
                orig_sigma = sigmas[s_idx] * scale_factor
                all_keypoints.append((orig_x, orig_y, orig_sigma, abs(val)))

        # 다음 옥타브를 위해 현재 옥타브의 s_idx = scales_per_octave 이미지를 1/2 다운샘플링
        base_next = gauss_imgs[scales_per_octave]
        current_img = base_next[::2, ::2]

    # 응답(대비) 크기 순으로 상위 max_points개만 유지
    all_keypoints.sort(key=lambda item: item[3], reverse=True)
    all_keypoints = all_keypoints[:max_points]

    if len(all_keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    xy = np.array([[kp[0], kp[1]] for kp in all_keypoints], dtype=np.float64)
    kp_scales = np.array([kp[2] for kp in all_keypoints], dtype=np.float64)
    return xy, kp_scales


# ==============================================================================
# 2. 특징점 기술 (Description): SIFT 기술자 (E1b 개선 옵션 포함)
# ==============================================================================

def compute_sift_descriptors(gray, keypoints, kp_scales=None,
                             use_orientation=True,
                             use_gaussian_window=False,
                             use_clip_renorm=False,
                             use_rootsift=False):
    """
    SIFT 기술자(128차원 벡터)를 계산합니다.
    기본(강의 버전):
      - 36-빈 그래디언트 히스토그램에서 주 방향(dominant orientation) 결정
      - 주 방향으로 회전된 16x16 윈도우, 4x4 셀별 8-빈 히스토그램
      - 단위 길이(L2) 정규화

    E1b 실험을 위한 개선 옵션(하나씩 켜고 끌 수 있음):
      - use_gaussian_window: 16x16 윈도우 내 픽셀에 중심 거리 기반 가우시안 가중치 부여
      - use_clip_renorm: 0.2 이상인 값을 0.2로 자른(clipping) 뒤 다시 L2 정규화 (조명 변화 강인성)
      - use_rootsift: L1 정규화 후 제곱근(sqrt) 적용 (RootSIFT, Arandjelovic & Zisserman 2012)
      - use_orientation: False로 두면 회전 불변성 제거 (비교용)
    """
    if len(keypoints) == 0:
        return np.zeros((0, 128), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)

    gray_f = to_gray_float(gray)
    h, w = gray_f.shape

    # 전체 이미지의 그래디언트 크기(magnitude)와 방향(orientation, 도 단위 0~360) 계산
    ix, iy = compute_gradients(gray_f)
    mag = np.sqrt(ix ** 2 + iy ** 2)
    ori = (np.degrees(np.arctan2(iy, ix)) + 360.0) % 360.0

    # 16x16 윈도우용 가우시안 가중치 맵 (표준편차 = 8.0 = 윈도우 너비의 절반)
    if use_gaussian_window:
        yy, xx = np.mgrid[-7.5:8.5, -7.5:8.5]
        gauss_win = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * (8.0 ** 2)))
    else:
        gauss_win = np.ones((16, 16), dtype=np.float64)

    descriptors = []
    valid_indices = []

    for idx, (kx, ky) in enumerate(keypoints):
        cx, cy = int(round(kx)), int(round(ky))

        # 회전 시 모서리가 잘리지 않도록 여유 반경(약 12픽셀) 확인
        if cx < 12 or cx >= w - 12 or cy < 12 or cy >= h - 12:
            continue

        # 1단계: 주 방향(Dominant Orientation) 구하기 (36-빈 히스토그램, 빈당 10도)
        if use_orientation:
            hist_36 = np.zeros(36, dtype=np.float64)
            patch_mag = mag[cy - 8:cy + 8, cx - 8:cx + 8]
            patch_ori = ori[cy - 8:cy + 8, cx - 8:cx + 8]

            bins = (patch_ori / 10.0).astype(int) % 36
            for b_val, m_val in zip(bins.ravel(), patch_mag.ravel()):
                hist_36[b_val] += m_val

            dominant_bin = int(np.argmax(hist_36))
            dominant_angle = dominant_bin * 10.0 + 5.0  # 빈의 중앙 각도
        else:
            dominant_angle = 0.0

        # 2단계: 주 방향으로 회전된 16x16 윈도우 샘플링 및 4x4 셀 x 8-빈 히스토그램 누적
        theta = np.radians(dominant_angle)
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        desc = np.zeros((4, 4, 8), dtype=np.float64)

        # 16x16 그리드 좌표 (-7.5 ~ +7.5)
        for row in range(16):
            u = row - 7.5
            cell_y = row // 4  # 0, 1, 2, 3
            for col in range(16):
                v = col - 7.5
                cell_x = col // 4  # 0, 1, 2, 3

                # 주 방향만큼 회전하여 원본 이미지 좌표 찾기
                rx = int(round(kx + (v * cos_t - u * sin_t)))
                ry = int(round(ky + (v * sin_t + u * cos_t)))

                if rx < 0 or rx >= w or ry < 0 or ry >= h:
                    continue

                # 상대 방향 각도 계산 (0~360도 -> 8개 빈, 빈당 45도)
                rel_ori = (ori[ry, rx] - dominant_angle + 360.0) % 360.0
                ori_bin = int(rel_ori / 45.0) % 8

                weight = mag[ry, rx] * gauss_win[row, col]
                desc[cell_y, cell_x, ori_bin] += weight

        vec = desc.ravel()  # 128차원 벡터로 펼치기

        # 3단계: 정규화
        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            continue
        vec = vec / norm

        # 개선 옵션 1: 0.2 클리핑 후 재정규화 (Lowe, 2004)
        if use_clip_renorm:
            vec = np.minimum(vec, 0.2)
            norm2 = np.linalg.norm(vec)
            if norm2 > 1e-8:
                vec = vec / norm2

        # 개선 옵션 2: RootSIFT (L1 정규화 후 제곱근)
        if use_rootsift:
            l1 = np.sum(np.abs(vec))
            if l1 > 1e-8:
                vec = np.sqrt(np.maximum(0.0, vec / l1))

        descriptors.append(vec)
        valid_indices.append(idx)

    if len(descriptors) == 0:
        return np.zeros((0, 128), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)

    return np.array(descriptors, dtype=np.float64), keypoints[valid_indices]


# ==============================================================================
# 3. 특징점 매칭 (Matching): 최근접 이웃 + 비율 테스트 (Ratio Test)
# ==============================================================================

def match_features(desc_a, desc_b, ratio=0.75):
    """
    두 기술자 집합 desc_a (N, 128), desc_b (M, 128) 사이에서
    유클리드 거리 기반 최근접 이웃 매칭과 비율 테스트를 수행합니다.
    ratio=None 이면 비율 테스트 없이 가장 가까운 1개만 매칭합니다.

    반환값: (K, 2) 정수 배열 (desc_a 인덱스, desc_b 인덱스)
    """
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), dtype=np.int64)

    # 행렬 연산으로 모든 쌍의 제곱 유클리드 거리 계산: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    a_sq = np.sum(desc_a ** 2, axis=1, keepdims=True)
    b_sq = np.sum(desc_b ** 2, axis=1, keepdims=True).T
    dist_sq = np.maximum(0.0, a_sq + b_sq - 2.0 * (desc_a @ desc_b.T))
    dists = np.sqrt(dist_sq)

    matches = []
    for i in range(len(desc_a)):
        # 거리가 가장 작은 2개의 인덱스 찾기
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


# ==============================================================================
# 4. 호모그래피 추정 (Homography): 좌표 정규화 + DLT (Ah=0) + RANSAC
# ==============================================================================

def normalize_points(pts):
    """
    Hartley의 좌표 정규화 (Coordinate Normalization):
    점들의 중심을 원점(0, 0)으로 이동시키고, 원점으로부터의 평균 거리가 sqrt(2)가 되도록 스케일링합니다.
    수백 단위의 픽셀 좌표로 인해 행렬 A의 열 스케일이 불균형해지는 수치적 불안정성을 해결합니다.

    반환값: (정규화된 점들, 3x3 정규화 변환 행렬 T)
    """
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
    """
    직접 선형 변환(DLT)으로 Ah = 0을 풀어 pts_a -> pts_b 호모그래피 H (3x3)를 구합니다.
    """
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

    # SVD를 통해 A의 가장 작은 특이값에 해당하는 오른쪽 특이벡터(Vt의 마지막 행)를 구함
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)

    if normalize:
        # 정규화 역변환: H = Tb^(-1) * H_norm * Ta
        H = np.linalg.inv(Tb) @ H @ Ta

    if abs(H[2, 2]) > 1e-8:
        H = H / H[2, 2]
    return H


def apply_homography(H, pts):
    """3x3 호모그래피 H를 (N, 2) 점들에 적용하여 변환된 (N, 2) 좌표를 반환합니다."""
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    proj = (H @ pts_h.T).T
    w = proj[:, 2:3]
    # 0으로 나누기 방지
    w = np.where(np.abs(w) < 1e-8, 1e-8, w)
    return proj[:, :2] / w


def ransac_homography(xy_a, xy_b, matches, num_iters=500, threshold=3.0,
                      refit=True, normalize=True, seed=42):
    """
    RANSAC을 사용하여 이상치(outlier)에 강인한 호모그래피를 추정합니다.
    반환값: (H, inlier_mask)
    """
    if len(matches) < 4:
        return np.eye(3, dtype=np.float64), np.zeros(len(matches), dtype=bool)

    rng = np.random.default_rng(seed)
    pts_a = xy_a[matches[:, 0]]
    pts_b = xy_b[matches[:, 1]]

    best_H = np.eye(3, dtype=np.float64)
    best_inliers = np.zeros(len(matches), dtype=bool)
    best_count = -1

    for _ in range(num_iters):
        # 1) 무작위로 4쌍의 매칭 선택
        sample_idx = rng.choice(len(matches), size=4, replace=False)
        H_cand = compute_homography_dlt(pts_a[sample_idx], pts_b[sample_idx], normalize=normalize)

        # 2) 모든 매칭 점에 대해 재투영 오차 계산
        projected = apply_homography(H_cand, pts_a)
        errors = np.linalg.norm(projected - pts_b, axis=1)
        inliers = errors < threshold
        count = int(np.sum(inliers))

        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_H = H_cand

    # 3) 선택된 모든 인라이어를 사용해 최종 호모그래피 재적합(refit)
    if refit and best_count >= 4:
        best_H = compute_homography_dlt(pts_a[best_inliers], pts_b[best_inliers], normalize=normalize)

    return best_H, best_inliers


# ==============================================================================
# 5. 체이닝 (Chaining): 기준 프레임 좌표계로 모든 호모그래피 통합
# ==============================================================================

def chain_homographies(pairwise_H, ref_idx):
    """
    pairwise_H[i]는 프레임 i를 프레임 i+1로 보내는 호모그래피(H_{i -> i+1})입니다.
    모든 프레임 k에 대해 기준 프레임 ref_idx로 매핑하는 호모그래피 H_{k -> ref} 리스트를 반환합니다.
    """
    num_frames = len(pairwise_H) + 1
    H_to_ref = [None] * num_frames
    H_to_ref[ref_idx] = np.eye(3, dtype=np.float64)

    # 기준 프레임보다 앞쪽 프레임들: k -> k+1 -> ... -> ref_idx
    for k in range(ref_idx - 1, -1, -1):
        H = H_to_ref[k + 1] @ pairwise_H[k]
        H_to_ref[k] = H / H[2, 2]

    # 기준 프레임보다 뒤쪽 프레임들: k -> k-1 -> ... -> ref_idx (역행렬 사용)
    for k in range(ref_idx + 1, num_frames):
        H_inv = np.linalg.inv(pairwise_H[k - 1])
        H = H_to_ref[k - 1] @ H_inv
        H_to_ref[k] = H / H[2, 2]

    return H_to_ref


# ==============================================================================
# 6. 워핑 (Warping): 순방향 워핑 vs 역방향 워핑 (최근접 이웃 / 이중 선형 보간)
# ==============================================================================

def compute_canvas_bounds(images, H_list):
    """모든 이미지를 변환했을 때 다 들어갈 수 있는 캔버스의 크기와 평행이동 오프셋을 계산합니다."""
    all_corners = []
    for img, H in zip(images, H_list):
        h, w = img.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
        warped_corners = apply_homography(H, corners)
        all_corners.append(warped_corners)

    all_corners = np.vstack(all_corners)
    min_x, min_y = np.floor(np.min(all_corners, axis=0)).astype(int)
    max_x, max_y = np.ceil(np.max(all_corners, axis=0)).astype(int)

    # 캔버스가 너무 커지는 것을 방지하기 위한 안전 상한 (예: 최대 6000px)
    canvas_w = min(6000, max(1, max_x - min_x + 1))
    canvas_h = min(4000, max(1, max_y - min_y + 1))

    # 음수 좌표를 0 이상으로 옮기는 평행이동 행렬
    T_offset = np.array([
        [1.0, 0.0, -min_x],
        [0.0, 1.0, -min_y],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    return (canvas_h, canvas_w), T_offset


def warp_forward(img, H, out_shape):
    """
    순방향 워핑 (Forward Warping): 입력 픽셀 (x, y)를 H로 변환하여 출력 위치에 찍습니다.
    출력 격자에 대응되지 않는 구멍(hole)이 생기는 한계를 비교하기 위해 구현합니다.
    """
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
    """
    역방향 워핑 (Inverse Warping): 출력 캔버스 모든 픽셀 (x', y')에 H^(-1)을 곱해
    원본 이미지에서 색상을 가져옵니다. 구멍이 생기지 않습니다.
    method: 'nearest' (최근접 이웃) 또는 'bilinear' (이중 선형 보간)
    """
    h, w = img.shape[:2]
    out_h, out_w = out_shape
    H_inv = np.linalg.inv(H)

    # 출력 캔버스의 모든 (x', y') 좌표 생성
    ys, xs = np.mgrid[0:out_h, 0:out_w]
    ones = np.ones_like(xs, dtype=np.float64)
    grid = np.stack([xs, ys, ones], axis=0).reshape(3, -1)  # (3, out_h * out_w)

    # H^(-1) 적용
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

    # 이중 선형 보간 (Bilinear Interpolation)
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


# ==============================================================================
# 7. 블렌딩 (Blending): 중첩 영역 중앙 기준 선형 알파(alpha) 블렌딩
# ==============================================================================

def blend_images(canvas_img, canvas_mask, new_img, new_mask, band_width=None):
    """
    기존 캔버스(I1)와 새로 워핑된 이미지(I2)를 블렌딩합니다.
    overlap 영역에서 alpha * I1 + (1 - alpha) * I2 공식을 사용합니다.
    - band_width == 0: 경계가 뚜렷한 hard seam (중첩 중앙 기준 왼쪽은 I1, 오른쪽은 I2)
    - band_width == 10, 50, 200: 중첩 영역의 x축 중앙을 기준으로 해당 폭(px) 내에서 alpha가 1 -> 0 선형 감소
    - band_width is None: 중첩 영역 전체 너비에 걸쳐 alpha가 1 -> 0 선형 감소 (수업 방식)
    """
    result = canvas_img.copy().astype(np.float64)
    only_new = new_mask & (~canvas_mask)
    result[only_new] = new_img[only_new]

    overlap = canvas_mask & new_mask
    if not np.any(overlap):
        return result.astype(np.uint8), canvas_mask | new_mask

    # 중첩 영역의 x좌표 범위와 중앙 계산
    _, overlap_xs = np.where(overlap)
    x_min = int(np.min(overlap_xs))
    x_max = int(np.max(overlap_xs))
    x_mid = 0.5 * (x_min + x_max)

    # 전체 행/열에 대한 x좌표 격자 생성
    h, w = canvas_img.shape[:2]
    x_grid = np.tile(np.arange(w, dtype=np.float64), (h, 1))

    if band_width == 0:
        # Hard seam: 중앙보다 왼쪽은 alpha=1 (기존 이미지), 오른쪽은 alpha=0 (새 이미지)
        alpha = np.where(x_grid <= x_mid, 1.0, 0.0)
    else:
        if band_width is None:
            half_band = max(1.0, 0.5 * (x_max - x_min))
        else:
            half_band = max(0.5, 0.5 * band_width)

        # [x_mid - half_band, x_mid + half_band] 구간에서 1 -> 0 선형 감소
        alpha = (x_mid + half_band - x_grid) / (2.0 * half_band)
        alpha = np.clip(alpha, 0.0, 1.0)

    alpha_3ch = alpha[overlap][..., None]
    blended_overlap = alpha_3ch * canvas_img[overlap] + (1.0 - alpha_3ch) * new_img[overlap]
    result[overlap] = blended_overlap

    return np.clip(result, 0, 255).astype(np.uint8), canvas_mask | new_mask
