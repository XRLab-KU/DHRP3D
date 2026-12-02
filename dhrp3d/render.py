"""Mesh overlay with pyrender at the full image resolution, camera K of the PEAR prediction (as Humanoid
inference_json.py: brown solid material, directional light from the camera, alpha blend on the image)."""
import os

import numpy as np

GL_FROM_CV = np.array([1., -1., -1.])  # OpenCV camera (y down, z forward) -> OpenGL camera (y up, z back)


class MeshRenderer:
    def __init__(self, faces, color=(70, 28, 8)):
        import pyrender
        import trimesh

        self.pyrender, self.trimesh = pyrender, trimesh
        self.faces = faces
        self.material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(color[0] / 255., color[1] / 255., color[2] / 255., 1.0), metallicFactor=0.0,
            roughnessFactor=0.6)
        self.r = None

    def render(self, verts_cam, K, W, H):
        """verts in the OpenCV camera frame -> (RGB [H, W, 3] uint8, mask [H, W] bool)."""
        pr = self.pyrender
        if self.r is None:
            self.r = pr.OffscreenRenderer(W, H)
        elif (self.r.viewport_width, self.r.viewport_height) != (W, H):
            self.r.viewport_width, self.r.viewport_height = W, H
        scene = pr.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.3, 0.3, 0.3])
        scene.add(pr.Mesh.from_trimesh(self.trimesh.Trimesh(verts_cam * GL_FROM_CV, self.faces, process=False),
                                       material=self.material, smooth=True))
        scene.add(pr.IntrinsicsCamera(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], znear=0.01, zfar=1000.))
        scene.add(pr.DirectionalLight(color=np.ones(3), intensity=3.0))  # at the camera, looking along -z
        rgb, depth = self.r.render(scene)
        return rgb, depth > 0

    def overlay(self, img_bgr, verts_cam, K, alpha=0.8):
        """Blend the mesh onto a BGR image in place."""
        H, W = img_bgr.shape[:2]
        rgb, mask = self.render(verts_cam, K, W, H)
        img_bgr[mask] = (alpha * rgb[mask][:, ::-1] + (1 - alpha) * img_bgr[mask]).clip(0, 255).astype(np.uint8)
        return img_bgr

    def close(self):
        if self.r is not None:
            self.r.delete()
            self.r = None
