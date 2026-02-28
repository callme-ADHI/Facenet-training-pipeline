import os
import cv2
import numpy as np
import json
import torch
import math
from collections import deque
from facenet_pytorch import MTCNN, InceptionResnetV1

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
HISTORY_LEN        = 5      # Frames for temporal smoothing
DEFAULT_THRESHOLD  = 0.50   # Fallback if metadata missing
IMG_SIZE           = 160

# ─────────────────────────────────────────────
#  UTILITIES
# ─────────────────────────────────────────────

def align_face(img_rgb, left_eye, right_eye):
    """Align face via affine rotation based on eye landmarks."""
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    angle = math.degrees(math.atan2(dy, dx))
    eye_center = (
        int((left_eye[0] + right_eye[0]) // 2),
        int((left_eye[1] + right_eye[1]) // 2),
    )
    M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    return cv2.warpAffine(img_rgb, M, (img_rgb.shape[1], img_rgb.shape[0]), flags=cv2.INTER_CUBIC)


def check_liveness(prev_face_gray, curr_face_gray):
    """Basic anti-spoofing via micro movement detection."""
    if prev_face_gray is None or curr_face_gray is None:
        return True
    diff     = cv2.absdiff(prev_face_gray, curr_face_gray)
    movement = np.mean(diff)
    return movement > 1.0


def load_all_identities(models_dir):
    """
    Scan models/ directory and load mean_embedding + threshold for every trained identity.
    Returns a list of dicts:
      [{ "name": str, "mean_embedding": np.ndarray, "threshold": float }, ...]
    """
    identities = []

    if not os.path.isdir(models_dir):
        return identities

    for folder in sorted(os.listdir(models_dir)):
        folder_path  = os.path.join(models_dir, folder)
        emb_path     = os.path.join(folder_path, "mean_embedding.npy")
        meta_path    = os.path.join(folder_path, "metadata.json")

        if not os.path.isfile(emb_path):
            continue

        mean_emb  = np.load(emb_path)
        threshold = DEFAULT_THRESHOLD

        if os.path.isfile(meta_path):
            with open(meta_path, "r") as f:
                meta      = json.load(f)
                threshold = meta.get("threshold", DEFAULT_THRESHOLD)

        identities.append({
            "name"          : folder,
            "mean_embedding": mean_emb,
            "threshold"     : threshold,
        })
        print(f"  ↳ Loaded identity: [{folder}]  threshold={threshold:.4f}")

    return identities


def identify_face(embedding, identities):
    """
    Compare embedding against all loaded identities using cosine similarity.
    Returns (best_name, best_similarity, threshold).
    """
    best_name = None
    best_sim  = -1.0
    best_thr  = DEFAULT_THRESHOLD

    for identity in identities:
        sim = float(np.dot(embedding, identity["mean_embedding"]))
        if sim > best_sim:
            best_sim  = sim
            best_name = identity["name"]
            best_thr  = identity["threshold"]

    return best_name, best_sim, best_thr


# ─────────────────────────────────────────────
#  REAL-TIME RECOGNITION
# ─────────────────────────────────────────────

def recognize():
    base_dir   = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")

    print("=" * 60)
    print("  Multi-User Face Recognition — Inference")
    print("  Mode: CPU | Embeddings: 512D (VGGFace2 FaceNet)")
    print("=" * 60)
    print("Loading trained identities from models/...")

    identities = load_all_identities(models_dir)

    if not identities:
        print("\n[ERROR] No trained identity models found.")
        print("        Run train.py first to train at least one identity.")
        return

    print(f"\nLoaded {len(identities)} identity(ies).\n")

    device = torch.device("cpu")
    print("Initializing MTCNN and FaceNet...")

    mtcnn  = MTCNN(device=device, keep_all=False)
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    print("Models loaded. Starting webcam... (Press 'q' to quit)\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    # State per-face tracking (single face mode)
    sim_history    = deque(maxlen=HISTORY_LEN)
    name_history   = deque(maxlen=HISTORY_LEN)
    prev_face_gray = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect face
        boxes, probs, landmarks = mtcnn.detect(img_rgb, landmarks=True)

        face_detected = False

        if boxes is not None and landmarks is not None:
            box      = boxes[0]
            landmark = landmarks[0]

            x1, y1, x2, y2 = [int(b) for b in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            left_eye, right_eye = landmark[0], landmark[1]

            # Align + crop
            aligned_rgb = align_face(img_rgb, left_eye, right_eye)
            face_crop   = aligned_rgb[y1:y2, x1:x2]

            if face_crop.shape[0] > 0 and face_crop.shape[1] > 0:
                face_detected = True

                # Liveness check
                curr_face_gray = cv2.resize(
                    cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY), (80, 80)
                )
                liveness_ok    = check_liveness(prev_face_gray, curr_face_gray)
                prev_face_gray = curr_face_gray

                # Preprocess
                face_resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
                face_tensor  = torch.tensor(face_resized).permute(2, 0, 1).float()
                face_tensor  = (face_tensor - 127.5) / 128.0

                # Generate embedding
                with torch.no_grad():
                    emb = resnet(face_tensor.unsqueeze(0).to(device)).cpu().numpy()[0]

                emb = emb / np.linalg.norm(emb)

                # Identify against all known identities
                best_name, best_sim, best_thr = identify_face(emb, identities)

                sim_history.append(best_sim)
                name_history.append(best_name)

                # Temporal smoothing
                avg_sim      = float(np.mean(sim_history))
                # Most common identity in history
                dominant_name = max(set(name_history), key=list(name_history).count)
                robust_match  = (
                    avg_sim >= best_thr
                    and sum(s >= best_thr for s in sim_history) >= (len(sim_history) * 0.6)
                )

                # Display decision
                if robust_match and liveness_ok:
                    color       = (0, 220, 0)
                    label       = f"Welcome, {dominant_name}"
                    status_text = f"Conf: {avg_sim:.2f} | MATCH"
                else:
                    color       = (0, 0, 220)
                    label       = "Not Permitted"
                    status_text = f"Conf: {avg_sim:.2f} | BLOCKED"

                # Draw bounding box + labels
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label,       (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, status_text, (x1, y2 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if not face_detected:
            sim_history.clear()
            name_history.clear()
            prev_face_gray = None
            cv2.putText(
                frame, "Waiting for face...", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2
            )

        # HUD — identity list
        hud_y = frame.shape[0] - (len(identities) * 20) - 10
        cv2.putText(frame, f"Identities: {len(identities)}", (10, hud_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        for i, idn in enumerate(identities):
            cv2.putText(frame, f"  • {idn['name']}", (10, hud_y + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        cv2.imshow("Face Recognition System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed.")


if __name__ == "__main__":
    recognize()
