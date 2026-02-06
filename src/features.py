import numpy as np
import cv2
import matplotlib.pyplot as plt
from rich import print
import sys
import os

# Add accelerated_features to path
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../accelerated_features"))
)

try:
    from modules.xfeat import XFeat
except ImportError:
    XFeat = None

_xfeat_instance = None


def get_xfeat():
    global _xfeat_instance
    if _xfeat_instance is None and XFeat is not None:
        _xfeat_instance = XFeat()
    return _xfeat_instance


def correspond_xfeat(img1, img2):
    """
    Find correspondences between two images using XFeat.
    Returns keypoints and matches compatible with cv2.
    """
    img1_cv = np.asarray(img1)
    img2_cv = np.asarray(img2)
    # XFeat expects numpy arrays (H, W, C) or (H, W), not necessarily uint8, but handle conversion if needed.
    # XFeat handles preprocessing internally.

    xfeat = get_xfeat()
    if xfeat is None:
        print("XFeat not available.")
        return [], [], []

    # XFeat match_xfeat returns matched points (N, 2)
    mkpts0, mkpts1 = xfeat.match_xfeat(img1_cv, img2_cv)

    # Convert to cv2.KeyPoint and cv2.DMatch
    # mkpts are numpy arrays of shape (N, 2)
    if len(mkpts0) == 0:
        return [], [], []

    kp1 = [cv2.KeyPoint(x=float(pt[0]), y=float(pt[1]), size=1) for pt in mkpts0]
    kp2 = [cv2.KeyPoint(x=float(pt[0]), y=float(pt[1]), size=1) for pt in mkpts1]

    # Create matches assuming queryIdx matches trainIdx (since xfeat returns aligned points)
    matches = [
        cv2.DMatch(_queryIdx=i, _trainIdx=i, _distance=0.0) for i in range(len(mkpts0))
    ]

    return kp1, kp2, matches


def correspond(img1, img2):
    img1_cv = np.asarray(img1)
    img2_cv = np.asarray(img2)
    if img1_cv.dtype != np.uint8:
        img1_cv = img1_cv.astype(np.uint8)
    if img2_cv.dtype != np.uint8:
        img2_cv = img2_cv.astype(np.uint8)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1_cv, None)
    kp2, des2 = sift.detectAndCompute(img2_cv, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return kp1 or [], kp2 or [], []

    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)
    return kp1, kp2, [m for m, n in matches if m.distance < 0.7 * n.distance]


def filter_matches_ransac(kp1, kp2, matches):
    if len(matches) < 4:
        return []
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    return [m for m, val in zip(matches, mask.ravel()) if val == 1]


def select_best_4(kp1, kp2, matches):
    """Select the 4 best matches by descriptor distance."""
    if len(matches) < 4:
        return [], [], []

    sorted_matches = sorted(matches, key=lambda x: x.distance)[:4]

    new_kp1 = [kp1[m.queryIdx] for m in sorted_matches]
    new_kp2 = [kp2[m.trainIdx] for m in sorted_matches]
    new_matches = [cv2.DMatch(i, i, m.distance) for i, m in enumerate(sorted_matches)]

    return new_kp1, new_kp2, new_matches


def compute_euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def get_rotation_matrix_from_euler(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    R_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    R_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    R_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

    return R_z @ R_y @ R_x


def get_relative_transform(pose1, pose2):
    x1, y1, z1, rx1, ry1, rz1 = pose1
    x2, y2, z2, rx2, ry2, rz2 = pose2

    R1 = get_rotation_matrix_from_euler(rx1, ry1, rz1)
    t1 = np.array([x1, y1, z1])

    R2 = get_rotation_matrix_from_euler(rx2, ry2, rz2)
    t2 = np.array([x2, y2, z2])

    R_rel = R2.T @ R1
    t_rel = R2.T @ (t1 - t2)

    return R_rel, t_rel


def filter_by_reprojection_error(
    cam, pose1, pose2, keypoints1, keypoints2, matches, depth1, threshold=200.0
):
    """
    Filter matches by 3D reprojection error.

    Args:
        cam: Camera object (for intrinsics and projection functions)
        pose1: Pose of camera 1 (query) [x, y, z, rx, ry, rz]
        pose2: Pose of camera 2 (target) [x, y, z, rx, ry, rz]
        keypoints1: Keypoints from image 1
        keypoints2: Keypoints from image 2
        matches: SIFT matches
        depth1: Depth map from camera 1
        threshold: Reprojection error threshold in pixels

    Returns:
        filtered_kp1: List of keypoints from image 1 that passed filtering
        filtered_kp2: List of keypoints from image 2 that passed filtering
        filtered_matches: List of geometrically consistent matches
    """
    depth_arr = np.asarray(depth1)
    filtered_matches = []
    filtered_kp1 = []
    filtered_kp2 = []

    R_rel, t_rel = get_relative_transform(pose1, pose2)

    for match in matches:
        idx1 = match.queryIdx
        idx2 = match.trainIdx

        u1, v1 = keypoints1[idx1].pt
        u2, v2 = keypoints2[idx2].pt

        v1_int, u1_int = int(round(v1)), int(round(u1))
        if not (0 <= v1_int < depth_arr.shape[0] and 0 <= u1_int < depth_arr.shape[1]):
            continue

        z1 = depth_arr[v1_int, u1_int]

        if not np.isfinite(z1) or z1 <= 0:
            continue

        point_cam1 = cam.backproject(np.array([u1, v1]), z1)
        point_cam2 = R_rel @ point_cam1 + t_rel

        if point_cam2[2] <= 0:
            continue

        projected_pt = cam.project(point_cam2)

        if projected_pt is None:
            continue

        if not (0 <= projected_pt[0] < cam.width and 0 <= projected_pt[1] < cam.height):
            continue

        reprojection_error = compute_euclidean_distance(projected_pt, [u2, v2])

        if reprojection_error < threshold:
            new_idx = len(filtered_kp1)
            new_match = cv2.DMatch(new_idx, new_idx, match.distance)
            filtered_matches.append(new_match)
            filtered_kp1.append(keypoints1[idx1])
            filtered_kp2.append(keypoints2[idx2])

    return filtered_kp1, filtered_kp2, filtered_matches


def select_non_collinear_matches(kp1, kp2, matches, threshold=50.0):
    """
    Remove collinear matches to ensure points are in general position.

    Args:
        kp1: Keypoints from image 1
        kp2: Keypoints from image 2
        matches: Match objects
        threshold: Minimum area threshold for triangle formed by any 3 points
                  (in pixels squared). Points forming smaller triangles are
                  considered collinear.

    Returns:
        filtered_kp1: Non-collinear keypoints from image 1
        filtered_kp2: Non-collinear keypoints from image 2
        filtered_matches: Non-collinear matches
    """
    if len(matches) < 3:
        return kp1, kp2, matches

    # Extract point coordinates
    pts1 = np.array([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.array([kp2[m.trainIdx].pt for m in matches])

    # Check both image 1 and image 2 points for collinearity
    def are_points_collinear(points, threshold):
        """Check if points are collinear using triangle area method."""
        n = len(points)
        if n < 3:
            return False, None

        # Check all combinations of 3 points
        for i in range(n - 2):
            for j in range(i + 1, n - 1):
                for k in range(j + 1, n):
                    # Compute area of triangle using cross product
                    p1, p2, p3 = points[i], points[j], points[k]

                    # Area = 0.5 * |cross product|
                    v1 = p2 - p1
                    v2 = p3 - p1
                    area = 0.5 * abs(v1[0] * v2[1] - v1[1] * v2[0])

                    if area < threshold:
                        return True, (i, j, k)

        return False, None

    # Iteratively remove collinear points
    filtered_indices = list(range(len(matches)))

    while len(filtered_indices) >= 3:
        current_pts1 = pts1[filtered_indices]
        current_pts2 = pts2[filtered_indices]

        # Check collinearity in both images
        collinear1, triplet1 = are_points_collinear(current_pts1, threshold)
        collinear2, triplet2 = are_points_collinear(current_pts2, threshold)

        if not collinear1 and not collinear2:
            break

        # Remove the point that creates collinearity
        # Choose the one with worst match quality (highest distance)
        if collinear1:
            triplet = triplet1
        else:
            triplet = triplet2

        # Find which of the 3 collinear points has the worst match
        worst_idx = max(
            triplet, key=lambda idx: matches[filtered_indices[idx]].distance
        )
        filtered_indices.pop(worst_idx)

    # Build filtered results
    if len(filtered_indices) < 3:
        return [], [], []

    filtered_kp1 = [kp1[matches[i].queryIdx] for i in filtered_indices]
    filtered_kp2 = [kp2[matches[i].trainIdx] for i in filtered_indices]
    filtered_matches = [
        cv2.DMatch(idx, idx, matches[i].distance)
        for idx, i in enumerate(filtered_indices)
    ]

    return filtered_kp1, filtered_kp2, filtered_matches


def plot_matches(img1, kp1, img2, kp2, matches):
    img1_cv = np.asarray(img1)
    img2_cv = np.asarray(img2)
    if img1_cv.dtype != np.uint8:
        img1_cv = img1_cv.astype(np.uint8)
    if img2_cv.dtype != np.uint8:
        img2_cv = img2_cv.astype(np.uint8)
    kp1_list = list(kp1) if not isinstance(kp1, list) else kp1
    kp2_list = list(kp2) if not isinstance(kp2, list) else kp2
    matches_list = list(matches) if not isinstance(matches, list) else matches

    res = cv2.drawMatches(
        img1_cv,
        kp1_list,
        img2_cv,
        kp2_list,
        matches_list,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    plt.figure(figsize=(15, 8))
    plt.imshow(res)
    plt.title(f"Feature Matches ({len(matches_list)} matches)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def select_spatially_diverse_matches(kp1, kp2, matches, img_width, img_height, k=4):
    """
    Select k matches. If k=4, ensures spatial diversity using 2x2 grid.
    Otherwise, selects top k by distance.
    """
    if len(matches) < k:
        return [], [], []

    if k == 4:
        # Divide image into 2x2 grid
        bins = [[] for _ in range(4)]

        for i, match in enumerate(matches):
            pt = kp1[match.queryIdx].pt

            # Determine which quadrant
            bin_x = 0 if pt[0] < img_width / 2 else 1
            bin_y = 0 if pt[1] < img_height / 2 else 1
            bin_idx = bin_y * 2 + bin_x

            bins[bin_idx].append((i, match.distance))

        # Get best match from each quadrant
        selected_indices = []
        for bin_matches in bins:
            if bin_matches:
                best_idx = min(bin_matches, key=lambda x: x[1])[0]
                selected_indices.append(best_idx)

        if len(selected_indices) < 4:
            # Fallback: not enough spatial diversity, just take best 4
            sorted_matches = sorted(enumerate(matches), key=lambda x: x[1].distance)
            selected_indices = [i for i, _ in sorted_matches[:4]]
    else:
        # Simple top-k selection
        sorted_matches = sorted(enumerate(matches), key=lambda x: x[1].distance)
        selected_indices = [i for i, _ in sorted_matches[:k]]

    new_kp1 = [kp1[matches[idx].queryIdx] for idx in selected_indices]
    new_kp2 = [kp2[matches[idx].trainIdx] for idx in selected_indices]
    new_matches = [
        cv2.DMatch(i, i, matches[idx].distance)
        for i, idx in enumerate(selected_indices)
    ]

    return new_kp1, new_kp2, new_matches


def full_pipeline(
    cam,
    desired_view,
    current_view,
    desired_depth=None,
    current_depth=None,
    desired_pose=None,
    current_pose=None,
    reproj_threshold=200.0,
    num_features=4,
):
    kpts1, kpts2, correspondences = correspond(desired_view, current_view)

    if (
        desired_pose is not None
        and current_pose is not None
        and desired_depth is not None
    ):
        fkpts1, fkpts2, filtered_matches = filter_by_reprojection_error(
            cam,
            desired_pose,
            current_pose,
            kpts1,
            kpts2,
            correspondences,
            desired_depth,
            reproj_threshold,
        )
    else:
        fkpts1, fkpts2, filtered_matches = kpts1, kpts2, correspondences

    ransac_filtered = filter_matches_ransac(fkpts1, fkpts2, filtered_matches)

    # Sort by distance first and limit to avoid performance issues with collinearity check
    ransac_filtered.sort(key=lambda m: m.distance)
    candidate_matches = ransac_filtered[:50]

    # Filter collinearity
    non_col_kp1, non_col_kp2, non_col_matches = select_non_collinear_matches(
        fkpts1, fkpts2, candidate_matches, threshold=300.0
    )

    best_kp1, best_kp2, best_matches = select_spatially_diverse_matches(
        non_col_kp1, non_col_kp2, non_col_matches, cam.width, cam.height, k=num_features
    )

    return best_kp1, best_kp2, best_matches


def full_pipeline_xfeat(
    cam,
    desired_view,
    current_view,
    desired_depth=None,
    current_depth=None,
    desired_pose=None,
    current_pose=None,
    reproj_threshold=200.0,
    num_features=4,
):
    """
    Full feature matching and filtering pipeline using XFeat.

    1. Match features between desired and current views using XFeat.
    2. Filter matches based on 3D reprojection error (consistency with depth and pose) - IF poses available.
    3. Filter matches using RANSAC (geometric consistency).
    4. Filter matches to remove collinear points (for stability in pose estimation).
    5. Select a spatially diverse subset of matches (e.g., 4 best spread out matches).

    Args:
        cam: Camera object.
        desired_view: Target image.
        current_view: Current image.
        desired_depth: Depth map of target image (optional).
        current_depth: Depth map of current image (optional).
        desired_pose: Pose of target camera (optional).
        current_pose: Pose of current camera (optional).
        reproj_threshold: Threshold for reprojection error filtering.
        num_features: Number of features to select.

    Returns:
        best_kp1: Filtered keypoints from desired view.
        best_kp2: Filtered keypoints from current view.
        best_matches: Final selected matches.
    """
    kpts1, kpts2, correspondences = correspond_xfeat(desired_view, current_view)

    if (
        desired_pose is not None
        and current_pose is not None
        and desired_depth is not None
    ):
        fkpts1, fkpts2, filtered_matches = filter_by_reprojection_error(
            cam,
            desired_pose,
            current_pose,
            kpts1,
            kpts2,
            correspondences,
            desired_depth,
            reproj_threshold,
        )
    else:
        fkpts1, fkpts2, filtered_matches = kpts1, kpts2, correspondences

    ransac_filtered = filter_matches_ransac(fkpts1, fkpts2, filtered_matches)

    # Sort by distance first (though XFeat matches currently have 0 distance, this keeps structure)
    ransac_filtered.sort(key=lambda m: m.distance)
    candidate_matches = ransac_filtered[:50]

    # Filter collinearity
    non_col_kp1, non_col_kp2, non_col_matches = select_non_collinear_matches(
        fkpts1, fkpts2, candidate_matches, threshold=300.0
    )

    best_kp1, best_kp2, best_matches = select_spatially_diverse_matches(
        non_col_kp1, non_col_kp2, non_col_matches, cam.width, cam.height, k=num_features
    )

    return best_kp1, best_kp2, best_matches
