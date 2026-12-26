import cv2
import torch
import numpy as np
import argparse
import os
from datetime import datetime
from torchvision import transforms, models
import timm
from collections import Counter

from insightface.app import FaceAnalysis
from ultralytics import YOLO

# ---------------------------
# ARGS
# ---------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=str, default="0",
                    help="Camera index (0, 1, ...) or HTTP/RTSP URL e.g. http://192.168.x.x:8080/video")
parser.add_argument("--video", type=str, default=None,
                    help="Path to a video file. If provided, overrides --camera.")
parser.add_argument("--frame", type=str, default=None,
                    help="Path to a single image file. Runs the model on just that "
                         "one frame and exits. Overrides --camera and --video.")
parser.add_argument("--frames", type=int, default=100,
                    help="Number of valid frames to collect before deciding (default 100).")
parser.add_argument("--threshold", type=float, default=0.4,
                    help="Fraction of frames a class needs to win (default 0.4).")
parser.add_argument("--min-area", type=int, default=4000)
parser.add_argument("--max-area", type=int, default=30000)
parser.add_argument("--headless", action="store_true",
                    help="Skip cv2.imshow (for batch/non-display runs).")
args = parser.parse_args()


# ---------------------------
# DEVICE
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------
# LOAD MODELS
# ---------------------------
resnet = models.resnet18(weights=None)
resnet.fc = torch.nn.Linear(resnet.fc.in_features, 3)
resnet.load_state_dict(torch.load("best_resnet.pth", map_location=device))
resnet = resnet.to(device).eval()

deit = timm.create_model('deit_tiny_patch16_224', pretrained=False)
deit.head = torch.nn.Linear(deit.head.in_features, 3)
deit.load_state_dict(torch.load("best_deit.pth", map_location=device))
deit = deit.to(device).eval()

labels_map = ["closed", "open", "non-testable"]


# ---------------------------
# CALIBRATION
# ---------------------------
calib = torch.load("calibration.pth", map_location=device)
TEMPERATURE = calib["temperature"]
print(f"Temperature: {TEMPERATURE:.4f}")


# ---------------------------
# TRANSFORM
# ---------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ---------------------------
# DETECTORS
# ---------------------------
app = FaceAnalysis()
app.prepare(ctx_id=0 if torch.cuda.is_available() else -1,
            det_size=(640, 640))

yolo_model = YOLO("yolov8n.pt")


# ---------------------------
# PREDICT
# ---------------------------
def predict(img):
    t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = (resnet(t) + deit(t)) / 2
        logits = logits / TEMPERATURE
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    closed_p, open_p, nt_p = probs[0], probs[1], probs[2]
    nt_p *= 0.5
    total = closed_p + open_p + nt_p
    closed_p /= total
    open_p /= total
    nt_p /= total

    if max(open_p, closed_p) < 0.3:
        return 2
    return 1 if open_p > closed_p else 0


# ---------------------------
# EYE CROP
# ---------------------------
# The classifier was trained on TIGHT eye strips (~2:1, eyebrow-to-under-eye),
# e.g. *_face0_eye.png at ~76x38 px. Feeding the top 60% of the whole face box
# is out-of-distribution and was making closed eyes read as "open".
# We use the two eye keypoints (insightface kps[0]/kps[1]) to extract an
# upright, tight strip centred on the eyes that matches the training data.
#
# IMPORTANT: this only works when the face is roughly upright (sitting/standing).
# For a lying casualty the head is heavily rolled and insightface's eye
# keypoints become unreliable, so the strip lands on random skin/hair. In that
# case we deliberately fall back to the legacy "top 60% of the face box" crop,
# which empirically works well for lying people.
EYE_SCALE_W = 2.2     # strip width  as a multiple of inter-ocular distance
EYE_SCALE_H = 1.1     # strip height as a multiple of inter-ocular distance
MAX_EYE_ROLL = 30.0   # deg; above this the head is too tilted -> use legacy crop
MIN_EYE_RATIO = 0.22  # inter-ocular dist / face width; below this kps are unreliable

def eye_crop_is_reliable(le, re, face_w):
    """True when the eye keypoints look trustworthy for a tight eye-strip crop."""
    d = float(np.hypot(re[0] - le[0], re[1] - le[1]))
    if d < 1 or face_w <= 0:
        return False
    roll = abs(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
    roll = min(roll, 180.0 - roll)          # fold to [0, 90]
    if roll > MAX_EYE_ROLL:
        return False                         # head too tilted (likely lying)
    if d / float(face_w) < MIN_EYE_RATIO:
        return False                         # eyes too close together (profile/bad kps)
    return True

def aligned_eye_crop(frame, le, re):
    cx = (le[0] + re[0]) / 2.0
    cy = (le[1] + re[1]) / 2.0
    d = float(np.hypot(re[0] - le[0], re[1] - le[1]))
    if d < 1:
        return None
    angle = np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, 1.0)
    rot = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))
    w = max(int(d * EYE_SCALE_W), 16)
    h = max(int(d * EYE_SCALE_H), 8)
    x1 = max(int(cx - w / 2), 0)
    y1 = max(int(cy - h / 2), 0)
    crop = rot[y1:y1 + h, x1:x1 + w]
    return crop if crop.size else None


# ---------------------------
# DETECT FACES
# ---------------------------
def detect_faces(frame):
    faces = app.get(frame)
    if len(faces) > 0:
        return faces, "insightface"

    results = yolo_model(frame, verbose=False)
    yolo_faces = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            fake = type('', (), {})()
            fake.bbox = np.array([x1, y1, x2, y2])
            fake.landmark_2d_106 = None
            fake.kps = None
            yolo_faces.append(fake)

    if yolo_faces:
        return yolo_faces, "yolo"
    return [], "none"


# ---------------------------
# PROCESS A SINGLE FRAME
# ---------------------------
# Shared by both the live capture loop and single-image (--frame) mode, so the
# detection/crop/predict logic only lives in one place. Draws annotations onto
# `frame` in-place, saves each face crop into save_dir, and returns the list of
# per-face predictions found in this frame plus the running valid_count.
def process_frame(frame, save_dir, valid_count):
    faces, mode = detect_faces(frame)
    predictions = []

    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)
        area = (x2 - x1) * (y2 - y1)

        crop = None
        if area < args.min_area or area > args.max_area:
            pred = 2
        else:
            # Preferred: tight eye strip from eye keypoints (upright faces).
            # Skip it when the head is too tilted (lying) or kps look unreliable.
            kps = getattr(face, "kps", None)
            if kps is not None and eye_crop_is_reliable(kps[0], kps[1], x2 - x1):
                crop = aligned_eye_crop(frame, kps[0], kps[1])
            # Fallback (lying faces, YOLO faces, bad kps): top 60% of face box.
            if crop is None:
                h = y2 - y1
                crop = frame[y1:y1 + int(0.6 * h), x1:x2]
            if crop is None or crop.size == 0:
                continue
            crop = cv2.resize(crop, (224, 224))
            pred = predict(crop)

        predictions.append(pred)
        valid_count += 1

        label = labels_map[pred]
        # Save the actual crop the model saw so labels can be verified.
        fname = f"{valid_count:04d}_{label}.jpg"
        save_img = crop if crop is not None else frame
        cv2.imwrite(os.path.join(save_dir, fname), save_img)
        color = (0, 255, 0) if pred == 1 else (0, 0, 255) if pred == 0 else (128, 128, 128)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} | A:{area}",
                    (x1, y1 - 10 if y1 > 20 else y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return predictions, valid_count


# ---------------------------
# SAVE DIRECTORY
# ---------------------------
run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
save_dir = os.path.join("captured_frames", run_id)
os.makedirs(save_dir, exist_ok=True)
print(f"Saving frames to: {save_dir}")

frame_predictions = []
valid_count = 0
total_read = 0

# ---------------------------
# SINGLE FRAME MODE
# ---------------------------
if args.frame:
    if not os.path.exists(args.frame):
        print(f"Frame file not found: {args.frame}")
        exit(1)

    frame = cv2.imread(args.frame)
    if frame is None:
        print(f"Could not read image: {args.frame}")
        exit(1)

    print(f"Frame: {args.frame}")

    total_read = 1
    frame_predictions, valid_count = process_frame(frame, save_dir, valid_count)

    # Save the full predicted frame (boxes + labels drawn on it), in addition
    # to the per-face eye crops already saved inside process_frame().
    cv2.imwrite(os.path.join(save_dir, f"frame_{total_read:04d}.jpg"), frame)
    print(f"Detected {valid_count} face(s) in frame.")

    if not args.headless:
        cv2.imshow("DARPA Eye Pipeline", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# ---------------------------
# OPEN SOURCE (VIDEO OR CAMERA)
# ---------------------------
else:
    if args.video:
        if not os.path.exists(args.video):
            print(f"Video file not found: {args.video}")
            exit(1)
        src = args.video
        print(f"Video file: {args.video}")
    else:
        src = int(args.camera) if args.camera.isdigit() else args.camera
        print(f"Camera: {args.camera}")

    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        print(f"Cannot open source: {src}")
        exit(1)

    print(f"Collecting {args.frames} valid frames...")

    # ---------------------------
    # CAPTURE LOOP
    # ---------------------------
    while valid_count < args.frames:
        ret, frame = cap.read()
        if not ret:
            print("Camera feed lost.")
            break

        total_read += 1
        preds, valid_count = process_frame(frame, save_dir, valid_count)
        frame_predictions.extend(preds)

        status = f"Valid frames: {valid_count}/{args.frames}"
        cv2.putText(frame, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # Save the full predicted frame (boxes + labels + status overlay) for
        # any frame where at least one face was processed.
        if preds:
            cv2.imwrite(os.path.join(save_dir, f"frame_{total_read:04d}.jpg"), frame)

        if not args.headless:
            cv2.imshow("DARPA Eye Pipeline", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                print("Aborted by user.")
                break

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()


# ---------------------------
# FINAL DECISION
# ---------------------------
print(f"\nRead {total_read} frames total, {valid_count} valid.")

def write_decision(final, total, o, c, n):
    """Persist the result next to the saved crops for later review."""
    if args.frame:
        source_label = f"frame {args.frame}"
    elif args.video:
        source_label = args.video
    else:
        source_label = f"camera {args.camera}"
    lines = [
        f"Source: {source_label}",
        f"Decision: {final}",
        f"Frames: {total}  (open={o}  closed={c}  non-testable={n})",
        (f"Open: {o/total*100:.1f}%  Closed: {c/total*100:.1f}%  "
         f"Non-testable: {n/total*100:.1f}%") if total else "Frames: 0",
        "Crop: rotation-aligned eye strip (upright) / legacy top-60% (lying), "
        "auto-routed by head roll",
    ]
    with open(os.path.join(save_dir, "decision.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if not frame_predictions:
    print("FINAL RESULT: NON-TESTABLE (no valid frames)")
    write_decision("NON-TESTABLE", 0, 0, 0, 0)
    exit()

counts = Counter(frame_predictions)
total = len(frame_predictions)

closed_ratio   = counts[0] / total
open_ratio     = counts[1] / total
non_test_ratio = counts[2] / total

print(f"Open:         {open_ratio*100:.1f}%")
print(f"Closed:       {closed_ratio*100:.1f}%")
print(f"Non-testable: {non_test_ratio*100:.1f}%")

if non_test_ratio >= args.threshold:
    if open_ratio > closed_ratio:
        final = "OPEN"
    elif closed_ratio > open_ratio:
        final = "CLOSED"
    else:
        final = "NON-TESTABLE"
elif closed_ratio >= args.threshold:
    final = "CLOSED"
elif open_ratio >= args.threshold:
    final = "OPEN"
elif open_ratio > 0.15 and closed_ratio > 0.15:
    final = "OPEN (BLINKING)"
else:
    final = "UNCERTAIN"

print(f"\nFINAL RESULT: {final}")
write_decision(final, total, counts[1], counts[0], counts[2])
print(f"Decision written to: {os.path.join(save_dir, 'decision.txt')}")