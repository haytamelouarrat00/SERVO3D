import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import imageio
import numpy as np
from rich import print


import cv2


def draw_camera_axes(image, camera_pose, size=50, origin=(70, 70)):
    """
    Draws X, Y, Z world axes in the corner of the image.
    The axis pointing into the image depth is not drawn.
    """
    rx, ry, rz = camera_pose[3:]
    # Open3D / Camera class uses Rz @ Ry @ Rx for camera-to-world
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    R_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    R_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    R_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

    R_wc = R_z @ R_y @ R_x
    R_cw = R_wc.T  # World to Camera

    # World axes in camera frame: v[0]=Right, v[1]=Up, v[2]=Backward
    axes = [
        (R_cw[:, 0], (255, 0, 0), "X"),
        (R_cw[:, 1], (0, 255, 0), "Y"),
        (R_cw[:, 2], (0, 0, 255), "Z"),
    ]

    # Find which axis is most "into the scene" (most negative v[2])
    into_idx = np.argmin([v[2] for v, c, l in axes])

    def get_pt(v):
        return (int(origin[0] + size * v[0]), int(origin[1] - size * v[1]))

    # Draw origin
    cv2.circle(image, origin, 4, (200, 200, 200), -1, cv2.LINE_AA)

    for i, (v, color, label) in enumerate(axes):
        if i == into_idx:
            # Skip the axis that goes into image depth
            continue
        target = get_pt(v)

        # v[2] is depth (+ is backward, - is forward)
        # If it's pointing away, make it look different
        if v[2] < 0:
            # Axis is pointing away from camera
            cv2.arrowedLine(image, origin, target, color, 2, cv2.LINE_AA, tipLength=0.3)
        else:
            # Axis is pointing towards camera
            cv2.line(image, origin, target, color, 1, cv2.LINE_AA)
            cv2.circle(
                image, target, 3, color, -1, cv2.LINE_AA
            )  # Dot for "pointing at you"

        # Label
        offset_target = (
            target[0] + (5 if v[0] >= 0 else -15),
            target[1] + (5 if v[1] <= 0 else -10),
        )
        cv2.putText(
            image,
            label,
            offset_target,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    return image


def plot_images(img1, img2, title1, title2):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(img1)
    axes[0].set_title(title1)
    axes[0].axis("off")

    axes[1].imshow(img2)
    axes[1].set_title(title2)
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


def get_rotation_matrix(roll, pitch, yaw):
    return R.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()


def save_simulation_gif(frames, filename="simulation.gif", fps=10):
    """Save list of RGB frames as GIF."""
    imageio.mimsave(filename, frames, fps=fps)
    print(f"Saved {filename}")


def compute_avg_depth(depth_image):
    """Compute average depth, ignoring NaNs and zeros."""
    valid_depths = depth_image[np.isfinite(depth_image) & (depth_image > 0)]
    if valid_depths.size == 0:
        return float("nan")
    return np.mean(valid_depths)
