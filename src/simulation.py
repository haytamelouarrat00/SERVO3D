import open3d as o3d
import matplotlib.pyplot as plt
import numpy as np
import cv2
from rich import print

from src.scene import SceneLoader
from src.camera import Camera
from src.features import (
    full_pipeline,
    full_pipeline_xfeat,
    get_relative_transform,
)
from src.control import compute_current_L, compute_normalized_L, compute_velocity
from src.utils import save_simulation_gif, compute_avg_depth


def fbvs(
    glb_filename,
    desired_pose,
    initial_pose,
    width=1280,
    height=720,
    max_iterations=500,
    error_threshold=1e-4,
    dt=0.1,
    num_correspondences=4,
    update_kpts=None,
    debug=False,
):
    loader = SceneLoader(glb_filename)
    model = loader.load_model()

    render = o3d.visualization.rendering.OffscreenRenderer(width, height)
    render.scene.set_background([0.8, 0.8, 0.8, 1.0])
    render.scene.set_lighting(
        render.scene.LightingProfile.MED_SHADOWS, [-0.577, -0.577, -0.577]
    )

    if glb_filename.lower().endswith((".glb", ".gltf", ".obj")):
        render.scene.add_model("my_model", model)
    else:
        mat = o3d.visualization.rendering.MaterialRecord()
        if isinstance(model, o3d.geometry.PointCloud):
            mat.shader = "defaultUnlit"
            mat.point_size = 2.0
            if not model.has_colors():
                model.paint_uniform_color([0.7, 0.7, 0.7])
        else:
            mat.shader = "defaultLit"
            if (
                hasattr(model, "has_triangle_normals")
                and not model.has_triangle_normals()
            ):
                model.compute_triangle_normals()
        render.scene.add_geometry("my_model", model, mat)

    cam = Camera(pose=desired_pose, width=width, height=height)
    desired_view = cam.get_view(render)
    desired_depth_moge = cam.estimate_depth_moge(desired_view)
    desired_avg_depth = compute_avg_depth(np.asarray(desired_depth_moge))
    if not np.isfinite(desired_avg_depth):
        raise RuntimeError("MoGe returned invalid depth for desired view.")
    desired_depth = np.full((height, width), desired_avg_depth, dtype=np.float32)

    cam.update_pose(initial_pose)
    initial_view = cam.get_view(render)
    current_depth_moge = cam.estimate_depth_moge(initial_view)
    current_avg_depth = compute_avg_depth(np.asarray(current_depth_moge))
    if not np.isfinite(current_avg_depth):
        raise RuntimeError("MoGe returned invalid depth for current view.")
    current_depth = np.full((height, width), current_avg_depth, dtype=np.float32)

    kpts_desired, _, _ = full_pipeline(
        cam,
        desired_view,
        initial_view,
        desired_depth,
        current_depth,
        desired_pose,
        initial_pose,
        num_features=num_correspondences,
    )

    if len(kpts_desired) < num_correspondences:
        raise RuntimeError(
            f"Not enough feature matches found: {len(kpts_desired)}. "
            f"Need at least {num_correspondences} for IBVS. Try adjusting poses or scene."
        )

    # Use only the specified number of correspondences
    kpts_desired = kpts_desired[:num_correspondences]

    desired_points_3d, desired_pixels = cam.backproject_points(
        kpts_desired, desired_depth
    )

    R_rel, t_rel = get_relative_transform(desired_pose, initial_pose)
    current_points_3d = []
    current_pixels = []
    for point_3d_desired in desired_points_3d:
        point_3d_current = R_rel @ point_3d_desired + t_rel
        pixel_projected = cam.project(point_3d_current)
        if pixel_projected is not None:
            current_pixels.append(pixel_projected)
            current_points_3d.append(point_3d_current)
    current_points_3d = np.array(current_points_3d)
    current_pixels = np.array(current_pixels)

    # Use constant MoGe average depth for all current points
    current_points_3d = np.array(
        [cam.backproject(pixel, current_avg_depth) for pixel in current_pixels]
    )

    L = compute_current_L(current_points_3d)
    v, err_norm = compute_velocity(current_pixels, desired_pixels, L, cam)
    velocity_norm = np.linalg.norm(v)
    trajectory = [initial_pose.copy()]
    errors = [err_norm]
    velocities = [v.copy()]
    views = [initial_view.copy()]
    plt.ion()
    fig = plt.figure(figsize=(28, 6))
    gs = fig.add_gridspec(1, 5, hspace=0.3, wspace=0.3)
    gif_frames = []

    ax_current = fig.add_subplot(gs[0, 0])
    ax_target = fig.add_subplot(gs[0, 1])
    ax_error = fig.add_subplot(gs[0, 2])
    ax_vel = fig.add_subplot(gs[0, 3])
    ax_3d = fig.add_subplot(gs[0, 4], projection="3d")

    iteration = 0

    while (
        err_norm > error_threshold
        and iteration < max_iterations
        and velocity_norm > 1e-6
    ):
        iteration += 1

        new_pose = cam.apply_velocity(v, dt=dt)
        cam.update_pose(new_pose)
        trajectory.append(new_pose.copy())

        current_view = cam.get_view(render)
        current_depth_moge = cam.estimate_depth_moge(current_view)
        current_avg_depth = compute_avg_depth(np.asarray(current_depth_moge))
        if not np.isfinite(current_avg_depth):
            raise RuntimeError("MoGe returned invalid depth for current view.")
        current_depth = np.full((height, width), current_avg_depth, dtype=np.float32)
        views.append(current_view.copy())

        re_detected = False
        if update_kpts is not None and iteration % update_kpts == 0:
            kpts_desired_new, kpts_current_new, _ = full_pipeline(
                cam,
                desired_view,
                current_view,
                desired_depth,
                current_depth,
                desired_pose,
                new_pose,
                num_features=num_correspondences,
            )

            if len(kpts_desired_new) >= num_correspondences:
                kpts_desired_new = kpts_desired_new[:num_correspondences]
                kpts_current_new = kpts_current_new[:num_correspondences]

                desired_points_3d, desired_pixels = cam.backproject_points(
                    kpts_desired_new, desired_depth
                )

                current_points_3d = []
                current_pixels = []
                for kpt in kpts_current_new:
                    pt = kpt.pt
                    u, v_coord = int(round(pt[0])), int(round(pt[1]))
                    if 0 <= u < cam.width and 0 <= v_coord < cam.height:
                        current_pixels.append(pt)
                        current_points_3d.append(cam.backproject(pt, current_avg_depth))
                current_points_3d = np.array(current_points_3d)
                current_pixels = np.array(current_pixels)
                re_detected = True

        if not re_detected:
            current_pixels_projected = []
            R_rel, t_rel = get_relative_transform(desired_pose, new_pose)
            for i, point_3d_desired in enumerate(desired_points_3d):
                point_3d_current = R_rel @ point_3d_desired + t_rel
                pixel_projected = cam.project(point_3d_current)
                current_pixels_projected.append(
                    pixel_projected
                    if pixel_projected is not None
                    else desired_pixels[i]
                )

            current_pixels = np.array(current_pixels_projected)
            current_points_3d = np.array(
                [cam.backproject(pixel, current_avg_depth) for pixel in current_pixels]
            )

        L = compute_current_L(current_points_3d)
        v, err_norm = compute_velocity(current_pixels, desired_pixels, L, cam)
        velocity_norm = np.linalg.norm(v)
        errors.append(err_norm)
        velocities.append(v.copy())

        # Visualization
        ax_current.clear()
        ax_current.imshow(current_view)
        ax_current.scatter(
            current_pixels[:, 0], current_pixels[:, 1], marker="x", c="lime", s=50
        )
        ax_current.set_title(f"Current View (Iter {iteration})")
        ax_current.axis("off")

        ax_target.clear()
        ax_target.imshow(desired_view)
        ax_target.scatter(
            desired_pixels[:, 0],
            desired_pixels[:, 1],
            marker="o",
            facecolors="none",
            edgecolors="red",
            s=50,
        )
        ax_target.set_title("Target View")
        ax_target.axis("off")

        ax_error.clear()
        ax_error.plot(errors, "b-")
        ax_error.set_title("Error Norm Evolution")
        ax_error.grid(True)

        ax_vel.clear()
        ax_vel.plot(np.array(velocities))
        ax_vel.set_title("Velocity Commands")
        ax_vel.grid(True)

        ax_3d.clear()
        traj_array = np.array(trajectory)
        ax_3d.plot(traj_array[:, 0], traj_array[:, 1], traj_array[:, 2], "b-")
        ax_3d.set_title("3D Trajectory")
        ax_3d.grid(True)

        plt.pause(0.01)
        fig.canvas.draw()
        frame = np.array(fig.canvas.buffer_rgba())[:, :, :3]
        gif_frames.append(frame)

        if debug:
            print(
                f"Iter {iteration}: Error = {err_norm:.4f}, |v| = {velocity_norm:.4f}"
            )

    plt.ioff()
    if gif_frames:
        save_simulation_gif(gif_frames, "simulation.gif", fps=10)
    plt.show()

    return {
        "converged": err_norm <= error_threshold,
        "iterations": iteration,
        "final_error": err_norm,
    }




def debug_alignment(model_path, pose, target_image, width=1280, height=720):
    """

    Simplest visualization for debugging alignment.

    Renders the model from the given pose and shows it next to the target image.

    """

    from src.utils import draw_camera_axes

    from src.features import full_pipeline_xfeat

    loader = SceneLoader(model_path)

    render = o3d.visualization.rendering.OffscreenRenderer(width, height)

    render.scene.set_background([0.8, 0.8, 0.8, 1.0])

    render.scene.set_lighting(
        render.scene.LightingProfile.MED_SHADOWS, [-0.577, -0.577, -0.577]
    )

    model = loader.load_model()

    if model_path.lower().endswith((".glb", ".gltf", ".obj")):

        render.scene.add_model("my_model", model)

    else:

        mat = o3d.visualization.rendering.MaterialRecord()

        mat.shader = "defaultLit"

        render.scene.add_geometry("my_model", model, mat)

    cam = Camera(pose=pose, width=width, height=height)

    rendered_image = cam.get_view(render)

    if isinstance(target_image, str):

        target_image = cv2.cvtColor(cv2.imread(target_image), cv2.COLOR_BGR2RGB)

    target_image = cv2.resize(target_image, (width, height))

    kp1, kp2, matches = full_pipeline_xfeat(cam, target_image, rendered_image)

    rendered_vis = draw_camera_axes(rendered_image.copy(), pose)

    target_vis = draw_camera_axes(target_image.copy(), pose)

    match_img = cv2.drawMatches(
        target_image,
        kp1,
        rendered_image,
        kp2,
        matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    plt.figure(figsize=(20, 15))

    plt.subplot(2, 2, 1)

    plt.imshow(rendered_vis)

    plt.title(f"Rendered View\nPose: {pose}")

    plt.axis("off")

    plt.subplot(2, 2, 2)

    plt.imshow(target_vis)

    plt.title("Target Image")

    plt.axis("off")

    plt.subplot(2, 1, 2)

    plt.imshow(match_img)

    plt.title(f"Matches ({len(matches)})")

    plt.axis("off")

    plt.tight_layout()

    plt.show()


def _setup_renderer(glb_filename, model, width, height):
    render = o3d.visualization.rendering.OffscreenRenderer(width, height)
    render.scene.set_background([0.8, 0.8, 0.8, 1.0])
    render.scene.set_lighting(
        render.scene.LightingProfile.MED_SHADOWS, [-0.577, -0.577, -0.577]
    )

    if glb_filename.lower().endswith((".glb", ".gltf", ".obj")):
        render.scene.add_model("my_model", model)
    else:
        mat = o3d.visualization.rendering.MaterialRecord()
        if isinstance(model, o3d.geometry.PointCloud):
            mat.shader = "defaultUnlit"
            mat.point_size = 2.0
            if not model.has_colors():
                model.paint_uniform_color([0.7, 0.7, 0.7])
        else:
            mat.shader = "defaultLit"
            if (
                hasattr(model, "has_triangle_normals")
                and not model.has_triangle_normals()
            ):
                model.compute_triangle_normals()
        render.scene.add_geometry("my_model", model, mat)

    return render


def _load_desired_view_image(desired_view_image, width, height):
    if isinstance(desired_view_image, str):
        bgr = cv2.imread(desired_view_image, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(
                f"Could not read desired image at '{desired_view_image}'."
            )
        desired_view = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        desired_view = np.asarray(desired_view_image)
        if desired_view.ndim == 2:
            desired_view = cv2.cvtColor(desired_view, cv2.COLOR_GRAY2RGB)
        elif desired_view.ndim == 3 and desired_view.shape[2] == 4:
            desired_view = cv2.cvtColor(desired_view, cv2.COLOR_RGBA2RGB)
        elif desired_view.ndim != 3 or desired_view.shape[2] != 3:
            raise ValueError(
                "desired_view_image must be an RGB image array or a path string."
            )

    if desired_view.dtype != np.uint8:
        desired_view = desired_view.astype(np.float32)
        if desired_view.max() <= 1.0:
            desired_view *= 255.0
        desired_view = np.clip(desired_view, 0, 255).astype(np.uint8)

    if desired_view.shape[1] != width or desired_view.shape[0] != height:
        desired_view = cv2.resize(
            desired_view, (width, height), interpolation=cv2.INTER_LINEAR
        )

    return desired_view


def _estimate_moge_depth_map(cam, image_rgb, label):
    depth_map = cam.estimate_depth_moge(image_rgb)
    if depth_map is None:
        raise RuntimeError(f"MoGe failed to estimate depth for {label}.")

    depth_map = np.asarray(depth_map, dtype=np.float32)
    if depth_map.ndim == 3 and depth_map.shape[0] == 1:
        depth_map = depth_map[0]
    if depth_map.ndim != 2:
        raise RuntimeError(f"Invalid MoGe depth shape for {label}: {depth_map.shape}")

    if depth_map.shape != (cam.height, cam.width):
        depth_map = cv2.resize(
            depth_map, (cam.width, cam.height), interpolation=cv2.INTER_LINEAR
        )

    return depth_map


def _sample_depth_values(depth_map, pixels, fallback_depth):
    depth = np.asarray(depth_map, dtype=np.float32)
    sampled_depth = np.empty((len(pixels),), dtype=np.float64)

    for i, pixel in enumerate(pixels):
        u = int(np.clip(np.round(pixel[0]), 0, depth.shape[1] - 1))
        v = int(np.clip(np.round(pixel[1]), 0, depth.shape[0] - 1))
        z = float(depth[v, u])
        if not np.isfinite(z) or z <= 0:
            z = fallback_depth
        sampled_depth[i] = z

    return sampled_depth


def _pixels_to_3d(cam, pixels, depth_map):
    depth = np.asarray(depth_map, dtype=np.float32)
    valid_depth = depth[np.isfinite(depth) & (depth > 0)]
    if valid_depth.size == 0:
        raise RuntimeError("MoGe depth map has no valid positive values.")

    fallback_depth = float(np.median(valid_depth))
    sampled_depth = _sample_depth_values(depth, pixels, fallback_depth)
    points_3d = np.array(
        [cam.backproject(pixel, z) for pixel, z in zip(pixels, sampled_depth)],
        dtype=np.float64,
    )
    return points_3d


def _extract_correspondences(
    cam,
    desired_view,
    current_view,
    desired_depth,
    current_depth,
    num_correspondences,
):
    kpts_desired, kpts_current, _ = full_pipeline_xfeat(
        cam,
        desired_view,
        current_view,
        desired_depth=desired_depth,
        current_depth=current_depth,
        desired_pose=None,
        current_pose=None,
        num_features=num_correspondences,
    )

    if (
        len(kpts_desired) < num_correspondences
        or len(kpts_current) < num_correspondences
    ):
        return None, None

    desired_pixels = np.array(
        [kp.pt for kp in kpts_desired[:num_correspondences]], dtype=np.float64
    )
    current_pixels = np.array(
        [kp.pt for kp in kpts_current[:num_correspondences]], dtype=np.float64
    )

    return desired_pixels, current_pixels


def _track_pixels_with_optical_flow(previous_view, current_view, pixels, width, height):
    if pixels is None or len(pixels) == 0:
        return pixels

    prev_gray = cv2.cvtColor(previous_view, cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor(current_view, cv2.COLOR_RGB2GRAY)
    prev_pts = pixels.astype(np.float32).reshape(-1, 1, 2)

    tracked_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=(21, 21),
        maxLevel=3,
    )

    if tracked_pts is None or status is None:
        return pixels

    tracked = tracked_pts.reshape(-1, 2).astype(np.float64)
    valid = status.reshape(-1).astype(bool)
    tracked[~valid] = pixels[~valid]
    tracked[:, 0] = np.clip(tracked[:, 0], 0, width - 1)
    tracked[:, 1] = np.clip(tracked[:, 1], 0, height - 1)

    return tracked


def _compute_hybrid_interaction_matrix(cam, current_points_3d, desired_points_3d):
    desired_scaled = desired_points_3d.copy()
    desired_median = float(np.median(desired_scaled[:, 2]))
    current_median = float(np.median(current_points_3d[:, 2]))

    if (
        np.isfinite(desired_median)
        and np.isfinite(current_median)
        and desired_median > 1e-6
    ):
        desired_scaled *= current_median / desired_median

    return compute_normalized_L(cam, current_points_3d, desired_scaled)


def fbvs_hybrid(
    glb_filename,
    desired_view_image,
    initial_pose,
    width=1280,
    height=720,
    max_iterations=500,
    error_threshold=1e-4,
    dt=0.1,
    num_correspondences=4,
    update_kpts=None,
    debug=False,
):
    """
    Hybrid feature-based visual servoing from an initial pose to a desired image.

    Unlike `fbvs`, the desired camera pose is unknown. This function estimates the
    target pose by minimizing image-space feature error between a rendered current
    view and the desired target image.
    """
    loader = SceneLoader(glb_filename)
    model = loader.load_model()
    render = _setup_renderer(glb_filename, model, width, height)

    initial_pose = np.asarray(initial_pose, dtype=np.float64)
    cam = Camera(pose=initial_pose, width=width, height=height)

    desired_view = _load_desired_view_image(desired_view_image, width, height)
    desired_depth = _estimate_moge_depth_map(cam, desired_view, "desired view")

    current_view = cam.get_view(render)
    current_depth = _estimate_moge_depth_map(cam, current_view, "initial current view")

    desired_pixels, current_pixels = _extract_correspondences(
        cam,
        desired_view,
        current_view,
        desired_depth,
        current_depth,
        num_correspondences,
    )
    if desired_pixels is None:
        raise RuntimeError(
            f"Not enough feature matches found for initialization. "
            f"Need at least {num_correspondences} correspondences."
        )

    desired_points_3d = _pixels_to_3d(cam, desired_pixels, desired_depth)
    current_points_3d = _pixels_to_3d(cam, current_pixels, current_depth)

    L = _compute_hybrid_interaction_matrix(cam, current_points_3d, desired_points_3d)
    v, err_norm = compute_velocity(current_pixels, desired_pixels, L, cam)
    velocity_norm = np.linalg.norm(v)

    trajectory = [initial_pose.copy()]
    errors = [err_norm]
    velocities = [v.copy()]
    views = [current_view.copy()]
    previous_view = current_view.copy()

    plt.ion()
    fig = plt.figure(figsize=(28, 6))
    gs = fig.add_gridspec(1, 5, hspace=0.3, wspace=0.3)
    gif_frames = []

    ax_current = fig.add_subplot(gs[0, 0])
    ax_target = fig.add_subplot(gs[0, 1])
    ax_error = fig.add_subplot(gs[0, 2])
    ax_vel = fig.add_subplot(gs[0, 3])
    ax_3d = fig.add_subplot(gs[0, 4], projection="3d")

    iteration = 0

    while (
        err_norm > error_threshold
        and iteration < max_iterations
        and velocity_norm > 1e-6
    ):
        iteration += 1

        new_pose = cam.apply_velocity(v, dt=dt)
        cam.update_pose(new_pose)
        trajectory.append(new_pose.copy())

        current_view = cam.get_view(render)
        current_depth = _estimate_moge_depth_map(
            cam, current_view, f"current view (iter {iteration})"
        )
        views.append(current_view.copy())

        re_detected = False
        if update_kpts is not None and update_kpts > 0 and iteration % update_kpts == 0:
            desired_pixels_new, current_pixels_new = _extract_correspondences(
                cam,
                desired_view,
                current_view,
                desired_depth,
                current_depth,
                num_correspondences,
            )
            if desired_pixels_new is not None:
                desired_pixels = desired_pixels_new
                current_pixels = current_pixels_new
                desired_points_3d = _pixels_to_3d(cam, desired_pixels, desired_depth)
                re_detected = True

        if not re_detected:
            current_pixels = _track_pixels_with_optical_flow(
                previous_view, current_view, current_pixels, width, height
            )

        current_points_3d = _pixels_to_3d(cam, current_pixels, current_depth)

        L = _compute_hybrid_interaction_matrix(cam, current_points_3d, desired_points_3d)
        v, err_norm = compute_velocity(current_pixels, desired_pixels, L, cam)
        velocity_norm = np.linalg.norm(v)
        errors.append(err_norm)
        velocities.append(v.copy())

        # Visualization
        ax_current.clear()
        ax_current.imshow(current_view)
        ax_current.scatter(
            current_pixels[:, 0], current_pixels[:, 1], marker="x", c="lime", s=50
        )
        ax_current.set_title(f"Current View (Iter {iteration})")
        ax_current.axis("off")

        ax_target.clear()
        ax_target.imshow(desired_view)
        ax_target.scatter(
            desired_pixels[:, 0],
            desired_pixels[:, 1],
            marker="o",
            facecolors="none",
            edgecolors="red",
            s=50,
        )
        ax_target.set_title("Target View")
        ax_target.axis("off")

        ax_error.clear()
        ax_error.plot(errors, "b-")
        ax_error.set_title("Error Norm Evolution")
        ax_error.grid(True)

        ax_vel.clear()
        ax_vel.plot(np.array(velocities))
        ax_vel.set_title("Velocity Commands")
        ax_vel.grid(True)

        ax_3d.clear()
        traj_array = np.array(trajectory)
        ax_3d.plot(traj_array[:, 0], traj_array[:, 1], traj_array[:, 2], "b-")
        ax_3d.set_title("3D Trajectory")
        ax_3d.grid(True)

        plt.pause(0.01)
        fig.canvas.draw()
        frame = np.array(fig.canvas.buffer_rgba())[:, :, :3]
        gif_frames.append(frame)

        if debug:
            print(
                f"Iter {iteration}: Error = {err_norm:.4f}, "
                f"|v| = {velocity_norm:.4f}, redetect = {re_detected}"
            )

        previous_view = current_view.copy()

    plt.ioff()
    if gif_frames:
        save_simulation_gif(gif_frames, "hybrid_simulation.gif", fps=10)
    plt.show()

    estimated_target_pose = np.array(trajectory[-1], dtype=np.float64)
    return {
        "converged": err_norm <= error_threshold,
        "iterations": iteration,
        "final_error": err_norm,
        "estimated_target_pose": estimated_target_pose,
        "final_pose": estimated_target_pose,
    }


def show_pose_view(glb_filename, pose, width=1280, height=720):
    loader = SceneLoader(glb_filename)
    model = loader.load_model()
    render = _setup_renderer(glb_filename, model, width, height)

    cam = Camera(pose=np.asarray(pose, dtype=np.float64), width=width, height=height)
    rendered_view = cam.get_view(render)

    plt.figure(figsize=(12, 7))
    plt.imshow(rendered_view)
    plt.title(f"Rendered View at Pose: {np.asarray(pose)}")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return rendered_view
