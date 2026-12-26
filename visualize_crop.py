import cv2
import numpy as np
import os
from insightface.app import FaceAnalysis

app = FaceAnalysis()
app.prepare(ctx_id=-1, det_size=(1024, 1024))

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("frame_dir", help="Path to captured_frames session folder")
vargs = parser.parse_args()
frame_dir = vargs.frame_dir
save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crop_debug")
os.makedirs(save_dir, exist_ok=True)

EYE_SCALE = 2.5

def crop_single_eye(frame, eye_pts, scale=EYE_SCALE):
    x_min, y_min = eye_pts.min(axis=0).astype(int)
    x_max, y_max = eye_pts.max(axis=0).astype(int)
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    side = max(int(max(x_max - x_min, y_max - y_min) * scale), 20)
    x1c = max(0, int(cx - side / 2))
    y1c = max(0, int(cy - side / 2))
    x2c = min(frame.shape[1], int(cx + side / 2))
    y2c = min(frame.shape[0], int(cy + side / 2))
    return frame[y1c:y2c, x1c:x2c], (x1c, y1c, x2c, y2c)

images = sorted(os.listdir(frame_dir))[:10]

for img_name in images:
    path = os.path.join(frame_dir, img_name)
    frame = cv2.imread(path)
    if frame is None:
        continue

    vis = frame.copy()
    faces = app.get(frame)
    print(f"{img_name} → {len(faces)} face(s) detected")

    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face.bbox.astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if face.landmark_2d_106 is not None:
            lm = face.landmark_2d_106
            for pt in lm[33:42].astype(int):
                cv2.circle(vis, tuple(pt), 2, (255, 0, 0), -1)
            for pt in lm[87:96].astype(int):
                cv2.circle(vis, tuple(pt), 2, (0, 255, 255), -1)

            left_crop,  (lx1, ly1, lx2, ly2) = crop_single_eye(frame, lm[33:42])
            right_crop, (rx1, ry1, rx2, ry2) = crop_single_eye(frame, lm[87:96])

            cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (255, 0, 0), 2)
            cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)

            if left_crop.size > 0:
                cv2.imwrite(os.path.join(save_dir, f"{img_name}_face{i}_left.jpg"),
                            cv2.resize(left_crop, (224, 224)))
            if right_crop.size > 0:
                cv2.imwrite(os.path.join(save_dir, f"{img_name}_face{i}_right.jpg"),
                            cv2.resize(right_crop, (224, 224)))

    cv2.imwrite(os.path.join(save_dir, f"{img_name}_annotated.jpg"), vis)

print(f"\nSaved to {save_dir}/")
