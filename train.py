import os
import glob
import cv2
import numpy as np
import json
import torch
import math
from datetime import datetime
from facenet_pytorch import MTCNN, InceptionResnetV1

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
THRESHOLD_BASE     = 0.50   # Minimum allowable threshold
EMBED_SIZE         = 512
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


def get_largest_face(boxes):
    """Select the largest bounding box by area when multiple faces are detected."""
    largest_idx = 0
    largest_area = 0
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        if area > largest_area:
            largest_area = area
            largest_idx = i
    return largest_idx


def process_image(img_path, mtcnn, resnet, device):
    """
    Process a single image:
      - Detect face (pick largest if multiple)
      - Align face
      - Generate 512D L2-normalized embedding
    Returns embedding or None if no face detected.
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Detect faces + landmarks — keep_all=True to find largest
    boxes, probs, landmarks = mtcnn.detect(img_rgb, landmarks=True)

    if boxes is None or landmarks is None:
        return None  # No face → skip

    # Pick largest face
    idx = get_largest_face(boxes)
    box      = boxes[idx]
    landmark = landmarks[idx]

    x1, y1, x2, y2 = [int(b) for b in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_rgb.shape[1], x2), min(img_rgb.shape[0], y2)

    # Align
    left_eye, right_eye = landmark[0], landmark[1]
    aligned_rgb = align_face(img_rgb, left_eye, right_eye)
    face_crop   = aligned_rgb[y1:y2, x1:x2]

    if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
        return None

    # Resize → normalize → tensor
    face_resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
    face_tensor  = torch.tensor(face_resized).permute(2, 0, 1).float()
    face_tensor  = (face_tensor - 127.5) / 128.0

    with torch.no_grad():
        emb = resnet(face_tensor.unsqueeze(0).to(device)).cpu().numpy()[0]

    # L2 normalize
    emb = emb / np.linalg.norm(emb)
    return emb


# ─────────────────────────────────────────────
#  MAIN TRAINING LOOP
# ─────────────────────────────────────────────

def train(force=False):
    base_dir     = os.path.dirname(os.path.abspath(__file__))
    images_dir   = os.path.join(base_dir, "dataset", "images")
    models_dir   = os.path.join(base_dir, "models")

    if not os.path.isdir(images_dir):
        print(f"[ERROR] Dataset directory not found: {images_dir}")
        return

    os.makedirs(models_dir, exist_ok=True)
    device = torch.device("cpu")

    # Build a set of identities that already have a trained model folder
    already_trained = {
        d for d in os.listdir(models_dir)
        if os.path.isdir(os.path.join(models_dir, d))
    }

    print("=" * 60)
    print("  Multi-User Face Recognition — Training Pipeline")
    print("  Mode: CPU | Embeddings: 512D (VGGFace2 FaceNet)")
    print("=" * 60)
    print("Initializing MTCNN and FaceNet...")

    mtcnn  = MTCNN(device=device, keep_all=True)   # keep_all=True for largest-face selection
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    print("Models loaded.\n")

    # Discover identity folders
    identity_folders = sorted([
        d for d in os.listdir(images_dir)
        if os.path.isdir(os.path.join(images_dir, d))
    ])

    if not identity_folders:
        print(f"[ERROR] No identity folders found inside: {images_dir}")
        return

    print(f"Found {len(identity_folders)} identity folder(s): {identity_folders}\n")

    trained_count  = 0
    skipped_count  = 0

    for identity in identity_folders:
        identity_img_dir = os.path.join(images_dir, identity)
        model_output_dir = os.path.join(models_dir, identity)

        print(f"─── Identity: [{identity}] " + "─" * (40 - len(identity)))

        # Skip if a model folder for this identity already exists in models/
        if not force and identity in already_trained:
            print(f"  ↳ Model folder already exists in models/{identity}/. Skipping. (use --force to retrain)\n")
            skipped_count += 1
            continue

        # Gather all images (jpg, jpeg, png, webp)
        image_paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG"):
            image_paths.extend(glob.glob(os.path.join(identity_img_dir, ext)))

        if not image_paths:
            print(f"  ↳ [WARN] No images found. Skipping.\n")
            continue

        print(f"  ↳ {len(image_paths)} image(s) found. Processing...")

        embeddings     = []
        total_images   = len(image_paths)
        valid_faces    = 0
        skipped_images = 0

        for img_path in image_paths:
            fname = os.path.basename(img_path)
            emb   = process_image(img_path, mtcnn, resnet, device)

            if emb is None:
                print(f"     [SKIP] No face detected → {fname}")
                skipped_images += 1
            else:
                embeddings.append(emb)
                valid_faces += 1

        if not embeddings:
            print(f"  ↳ [ERROR] No valid faces found for [{identity}]. Skipping model save.\n")
            continue

        # Aggregate
        embeddings      = np.array(embeddings)            # (N, 512)
        mean_embedding  = np.mean(embeddings, axis=0)
        mean_embedding  = mean_embedding / np.linalg.norm(mean_embedding)  # L2 normalize mean

        # Compute adaptive threshold
        similarities = [float(np.dot(mean_embedding, e)) for e in embeddings]
        mean_sim     = float(np.mean(similarities))
        std_sim      = float(np.std(similarities))
        threshold    = max(THRESHOLD_BASE, mean_sim - (2 * std_sim))

        # Save model artifacts
        os.makedirs(model_output_dir, exist_ok=True)

        np.save(os.path.join(model_output_dir, "mean_embedding.npy"), mean_embedding)
        np.save(os.path.join(model_output_dir, "all_embeddings.npy"), embeddings)

        metadata = {
            "identity"          : identity,
            "total_images"      : total_images,
            "valid_faces"       : valid_faces,
            "skipped_images"    : skipped_images,
            "threshold"         : threshold,
            "mean_similarity"   : mean_sim,
            "std_similarity"    : std_sim,
            "training_timestamp": datetime.now().isoformat(),
        }
        with open(os.path.join(model_output_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"  ↳ ✅ Trained successfully.")
        print(f"     Valid faces   : {valid_faces}/{total_images}")
        print(f"     Threshold     : {threshold:.4f}")
        print(f"     Model saved → models/{identity}/\n")
        trained_count += 1

    # Summary
    print("=" * 60)
    print(f"  Training Complete.")
    print(f"  Trained   : {trained_count} identity(ies)")
    print(f"  Skipped   : {skipped_count} (already trained)")
    print(f"  Models dir: {models_dir}")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    force_mode = "--force" in sys.argv
    if force_mode:
        print("[INFO] Force mode enabled — will retrain all identities.\n")
    train(force=force_mode)
