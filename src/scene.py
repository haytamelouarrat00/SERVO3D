import open3d as o3d
import numpy as np
import os
import cv2


class SceneLoader:
    def __init__(self, file_path):
        self.file_path = file_path

    def load_model(self):
        if not os.path.exists(self.file_path):
            print(f"Error: File '{self.file_path}' not found.")
            return None

        ext = os.path.splitext(self.file_path)[1].lower()
        print(f"Loading {self.file_path}...")

        if ext in [".glb", ".gltf", ".obj"]:
            # Loads model with material support
            return o3d.io.read_triangle_model(self.file_path)
        elif ext == ".ply":
            # Prefer triangle mesh when faces exist; fall back to point cloud otherwise
            mesh = o3d.io.read_triangle_mesh(self.file_path)
            if len(mesh.triangles) > 0:
                return mesh
            pcd = o3d.io.read_point_cloud(self.file_path)
            if len(pcd.points) > 0:
                if len(pcd.points) > 50_000_000:
                    print(
                        f"Scene has more than 50M points ({len(pcd.points)}). Downsampling to 10%..."
                    )
                    pcd = pcd.random_down_sample(sampling_ratio=0.1)
                return pcd
            return mesh
        else:
            # Fallback to general mesh reading
            return o3d.io.read_triangle_mesh(self.file_path)
