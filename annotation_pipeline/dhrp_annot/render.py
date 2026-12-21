"""SMPL-X overlay of an annotation on its frame (--vis)."""
import os
import sys

if sys.platform.startswith('linux'):
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')   # no display needed

import cv2
import numpy as np
import pyrender
import trimesh

from .skeleton import BONES, JOINT_NAMES, NECK, NOSE

BLUE, GREEN, RED = (255, 128, 0), (0, 200, 0), (0, 0, 255)   # BGR: left, center, right
COLORS = [GREEN if j in (NOSE, NECK) else BLUE if name[0] == 'L' else RED for j, name in enumerate(JOINT_NAMES)]


class Renderer:
    def __init__(self, body):
        self.body = body
        self.gl = pyrender.OffscreenRenderer(640, 480)
        self.scene = pyrender.Scene(ambient_light=(0.3, 0.3, 0.3), bg_color=(0, 0, 0, 0))
        self.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.0))
        self.cam = pyrender.IntrinsicsCamera(1.0, 1.0, 0.0, 0.0)
        self.scene.add(self.cam)
        self.material = pyrender.MetallicRoughnessMaterial(baseColorFactor=(0.65, 0.74, 0.86, 1.0), metallicFactor=0.0, roughnessFactor=0.8)

    def mesh(self, img, smplx, alpha=0.7):
        """img with the mesh of the annotation blended in."""
        c = smplx['cam']
        verts = self.body.numpy(np.array(smplx['pose']), np.array(smplx['shape']))[0].astype(np.float64)
        verts = (verts + np.array(c['T'])) * [1, -1, -1]   # OpenCV -> OpenGL axes
        depth = -verts[:, 2]
        self.gl.viewport_height, self.gl.viewport_width = img.shape[:2]
        self.cam.fx = self.cam.fy = c['f']
        self.cam.cx, self.cam.cy = c['c']
        self.cam.znear = max(0.05, depth.min() - 1.0)
        self.cam.zfar = max(depth.max() + 1.0, self.cam.znear + 1.0)
        node = self.scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(verts, self.body.faces, process=False), material=self.material))
        rgb, z = self.gl.render(self.scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
        self.scene.remove_node(node)
        out, m = img.copy(), z > 0
        out[m] = (alpha * rgb[m][:, ::-1] + (1 - alpha) * img[m]).astype(np.uint8)
        return out

    def draw(self, img, annot, text):
        """Mesh and keypoints of a valid frame, a red border on an excluded one (annot None); text at the top left."""
        img = draw_keypoints(self.mesh(img, annot['smplx']), np.array(annot['key'])) if annot else img.copy()
        s = max(0.5, max(img.shape[:2]) / 1600)
        if not annot:
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), RED, max(4, round(8 * s)))
        for color, t in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(img, text, (int(16 * s), int(36 * s)), cv2.FONT_HERSHEY_SIMPLEX, s, color, max(1, round(t * s)), cv2.LINE_AA)
        return img


def draw_keypoints(img, key):
    r = max(2, round(max(img.shape[:2]) / 480))
    pt = [tuple(np.round(k[:2]).astype(int).tolist()) for k in key]
    for a, b in BONES:
        if key[a, 2] and key[b, 2]:
            cv2.line(img, pt[a], pt[b], COLORS[b], max(1, r // 2), cv2.LINE_AA)
    for j in np.flatnonzero(key[:, 2]):
        cv2.circle(img, pt[j], r, COLORS[j], -1, cv2.LINE_AA)
    return img
