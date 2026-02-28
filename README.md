# Facenet Training Pipeline

A fully offline, CPU-based multi-user face recognition system built with MTCNN face detection and FaceNet 512D embeddings. Supports unlimited identities, adaptive thresholds, and real-time webcam inference — no cloud, no GPU required.

---

## Table of Contents

- [Project Structure](#project-structure)
- [System Requirements](#system-requirements)
- [Python Dependencies](#python-dependencies)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Adding a New Identity](#adding-a-new-identity)

---

## Project Structure

```
prototype/
├── dataset/
│   └── images/
│       └── <Person_Name>/     ← one folder per identity
│           ├── img1.jpg
│           └── ...
│
├── models/
│   └── <Person_Name>/         ← auto-generated after training
│       ├── mean_embedding.npy
│       ├── all_embeddings.npy
│       └── metadata.json
│
├── videos/                    ← place raw .mp4 videos here
│
├── extract_frames.py          ← Stage 1: extract frames from video
├── train.py                   ← Stage 2: train face embeddings
├── recognize.py               ← Stage 3: real-time recognition
├── run.sh                     ← convenience runner script
├── requirements.txt           ← Python dependencies
├── algorithm.txt              ← full algorithm documentation
└── README.md
```

---

## System Requirements

| Requirement | Minimum |
|---|---|
| Operating System | Ubuntu 20.04+ / Debian / macOS |
| Python Version | **Python 3.8 or higher** |
| RAM | 4 GB (8 GB recommended) |
| Webcam | Any USB or built-in webcam |
| Internet | Required only for first-time model download (FaceNet weights) |

> **No GPU required.** The entire pipeline runs on CPU only.

---

## Python Dependencies

All dependencies are listed in `requirements.txt`. Here is a detailed explanation of what each one does:

---

### 1. `torch` — PyTorch
**What it is:** The core deep learning framework used to run the FaceNet neural network.

**Why we need it:** FaceNet (InceptionResnetV1) is a PyTorch model. All tensor operations, forward passes, and embedding generation happen inside PyTorch. We use CPU mode only — no CUDA required.

**Install size:** ~200 MB

---

### 2. `torchvision`
**What it is:** The official PyTorch computer vision library.

**Why we need it:** Required as a dependency by `facenet-pytorch`. Provides image transforms and tensor utilities used internally by the FaceNet model loader.

---

### 3. `torchaudio`
**What it is:** PyTorch's audio extension library.

**Why we need it:** Not directly used in this project, but required to complete the full PyTorch ecosystem installation. Some environments throw errors without it.

---

### 4. `facenet-pytorch`
**What it is:** A PyTorch implementation of MTCNN (face detector) and FaceNet (InceptionResnetV1 — face embedding model).

**Why we need it:** This is the heart of the system.
- **MTCNN** detects faces in images/video frames and returns bounding boxes + 5-point facial landmarks (eyes, nose, mouth corners).
- **InceptionResnetV1** converts a 160×160 face image into a 512-dimensional embedding vector that uniquely represents that face.

On first run, it automatically downloads pretrained weights (~100 MB) from the internet and caches them locally.

---

### 5. `opencv-python` (cv2)
**What it is:** OpenCV — the industry-standard computer vision library.

**Why we need it:** Used throughout the entire pipeline for:
- Reading image files (`cv2.imread`)
- Reading video files frame by frame (`cv2.VideoCapture`)
- Color space conversion BGR ↔ RGB (`cv2.cvtColor`)
- Face alignment via affine transforms (`cv2.warpAffine`)
- Resizing images (`cv2.resize`)
- Drawing bounding boxes and text on frames (`cv2.rectangle`, `cv2.putText`)
- Displaying the live webcam window (`cv2.imshow`)

---

### 6. `numpy`
**What it is:** The fundamental numerical computing library for Python.

**Why we need it:** All face embeddings are 512-dimensional NumPy arrays. We use NumPy for:
- Storing and stacking embedding matrices
- Computing mean vectors (`np.mean`)
- L2 normalization (`np.linalg.norm`)
- Cosine similarity (`np.dot`)
- Saving/loading `.npy` model files (`np.save`, `np.load`)

---

## Installation

### Step 1 — Clone the repository
```bash
git clone https://github.com/callme-ADHI/Facenet-training-pipeline.git
cd Facenet-training-pipeline
```

### Step 2 — Create a Python virtual environment
```bash
python3 -m venv venv
```

### Step 3 — Activate the virtual environment
```bash
# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### Step 4 — Install all dependencies
```bash
pip install -r requirements.txt
```

> On first run of `train.py` or `recognize.py`, FaceNet will automatically download pretrained weights. Requires internet connection once.

---

## Usage

### Option A — Use the run script (recommended)
```bash
chmod +x run.sh

./run.sh extract      # Stage 1: Extract frames from videos
./run.sh train        # Stage 2: Train face embeddings
./run.sh recognize    # Stage 3: Start real-time recognition
./run.sh all          # Run full pipeline end-to-end
```

### Option B — Run scripts directly
```bash
# Stage 1 — Extract frames from video
python3 extract_frames.py

# Stage 2 — Train all identities
python3 train.py

# Force retrain (ignores already-trained markers)
python3 train.py --force

# Stage 3 — Start webcam recognition
python3 recognize.py
```

---

## How It Works

The pipeline has three stages:

**Stage 1 — Frame Extraction**
Raw `.mp4` videos placed in `videos/` are sampled frame-by-frame using OpenCV. Every 5 frames, 2 are saved to `dataset/images/<Name>/` as JPEG files with unique filenames.

**Stage 2 — Training**
For each identity folder in `dataset/images/`, MTCNN detects the face in each image. The face is aligned using eye landmarks, cropped, resized to `160×160`, and passed through FaceNet to produce a 512-dimensional embedding. All embeddings are aggregated into a mean vector, L2 normalized, and saved to `models/<Name>/`. A `.trained` marker file is created to prevent re-training on future runs.

**Stage 3 — Recognition**
All trained identity models are loaded into memory. For each webcam frame, MTCNN detects the face, FaceNet generates an embedding, and cosine similarity is computed against every loaded identity. The identity with the highest similarity above its threshold is shown with a green bounding box. Unknown faces show a red box labeled "Not Permitted".

For full algorithm details, see [`algorithm.txt`](algorithm.txt).

---

## Adding a New Identity

1. Create a folder: `dataset/images/PersonName/`
2. Add at least 10–20 photos of that person inside the folder
3. Run training:
   ```bash
   python3 train.py
   ```
4. The new identity is automatically detected and trained — no code changes needed.

---

## License

This project is for research and prototyping purposes.
