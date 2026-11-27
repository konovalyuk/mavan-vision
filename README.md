# Mavan Vision

Image and video object detection with RF-DETR, plus photo-based Face Analysis with RetinaFace and ArcFace. The project includes local runners and a FastAPI API. Face Analysis supports detection, enrollment, folder enrollment, identification and 1:1 verification.

## Project structure

```text
mavan_vision/
├── main.py                         # FastAPI app and top-level lifespan
├── .env
├── pyproject.toml
├── requirements/
├── scripts/
│   ├── run_image_detection.py
│   └── run_video_detection.py
├── src/mavan_vision/
│   ├── config/paths.py             # Central project/data paths
│   ├── object_detection.py         # Image use case, result types and small detector interface
│   ├── rfdetr.py                   # RF-DETR/PyTorch adapter
│   ├── video_detection.py          # Video use case
│   ├── face_analysis.py            # Face use cases and small model/storage interfaces
│   ├── face_backend.py             # FaceXLib RetinaFace/ArcFace adapter
│   ├── face_gallery.py             # SQLite gallery adapter
│   ├── model_lock.py               # Shared GPU inference lock
│   ├── video_source.py             # CamGear adapter
│   └── api/
│       ├── routes.py               # HTTP endpoints
│       └── settings.py             # .env settings
├── data/
│   ├── samples/images/
│   ├── samples/videos/
│   ├── local/
│   ├── uploads/
│   ├── outputs/object_detection/
│   ├── outputs/face_analysis/
│   └── tmp/
└── tests/
```

The code is intentionally kept small. `ObjectDetector` and `FaceBackend` separate the image/video and face use cases from their model libraries. The SQLite gallery is kept in its own adapter, and `open_camgear_source` separates video capture from video processing. No use-case service loads a model. Model-library imports stay inside their adapters. Both model adapters use one small shared lock so RF-DETR and FaceXLib do not execute GPU inference simultaneously on the same device.

## RF-DETR integration

One native model is created at startup:

```python
model = RFDETRSmall(device="cuda")
predictor = RFDETRInference(model)
```

Both image and frame inference call `predictor.predict(image_rgb, ...)`. Source-level video mode calls the same predictor with `stream=True`. `RFDETRInference` borrows the live model; it does not duplicate its weights. This keeps all RF-DETR-specific code in `src/mavan_vision/rfdetr.py`.

The video runner retains two input modes:

- `FRAME_BY_FRAME`: CamGear reads frames; the shared predictor detects objects in each frame. This retains direct control over YouTube capture resolution and FPS.
- `RFDETR_STREAM`: RF-DETR opens the source and lazily yields frame detections. This uses the same predictor and model.

## Environment setup

The project targets the existing Ubuntu 26.04 / Python 3.14 environment. Create the virtual environment:

```bash
cd ~/my/python/mavan_vision
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install the tested CUDA wheels first:

```bash
python -m pip install -r requirements/torch-cu126.txt
```

Install computer-vision dependencies:

```bash
python -m pip install -r requirements/runtime-desktop.txt
```

**OpenCV:** install only `opencv-python` in this environment. Do not install `opencv-python-headless` alongside it. The optional `rfdetr[stream]` extra can pull the headless wheel, so the project installs its stream packages explicitly instead.

Install the project and optional dependencies:

```bash
python -m pip install --no-deps -e .
python -m pip install -r requirements/web.txt
python -m pip install -r requirements/dev.txt
```

The local video runner also uses CamGear from `vidgear[core]`, installed by `runtime-desktop.txt`. `RFDETR_STREAM` requires the stream dependencies (`mss` and `yt-dlp`), which are included there. FaceXLib is optional and installed separately with `requirements/face.txt`.

Copy the environment template:

```bash
cp .env.example .env
```

Check the environment:

```bash
python -m pip check
python -m pip list | grep -Ei 'torch|torchvision|opencv|rfdetr|vidgear|yt-dlp|mss|fastapi'
```

Expected core versions for this workstation:

- PyTorch `2.14.1+cu126`
- TorchVision `0.29.1+cu126`
- CUDA Runtime `12.6`
- OpenCV `5.1.0.95`
- RF-DETR `1.12.1`

Do not use a generic Torch install command after the CUDA-specific wheels have been installed.


## PyCharm

1. Open the project root (the directory containing `main.py` and `pyproject.toml`).
2. Select `.venv/bin/python` as the project interpreter.
3. Mark `src/` as **Sources Root**.
4. Open the root `main.py`. PyCharm can identify `app = FastAPI(...)` directly; there is no second `api/main.py` and no `create_app()` factory.

## Run image detection

Place images in `data/samples/images/`. Edit the `USER CONFIGURATION` section in `scripts/run_image_detection.py`, then run:

```bash
python scripts/run_image_detection.py
```

Change `MODEL_SIZE`, `CONFIDENCE_THRESHOLD`, `TARGET_CLASSES`, `SAVE_RESULT` or `DISPLAY` at the top of the script.

## Run video detection

Edit the `USER CONFIGURATION` section in `scripts/run_video_detection.py`:

```python
VIDEO_SOURCE = SAMPLE_VIDEOS_DIR / "video1.mp4"  # or a YouTube/RTSP URL
INFERENCE_MODE = InferenceMode.FRAME_BY_FRAME
```

Run:

```bash
python scripts/run_video_detection.py
```

Press `q` or `Esc` to stop display mode. `FRAME_BY_FRAME` uses CamGear; `RFDETR_STREAM` delegates source decoding to RF-DETR. Keep `STREAM_BATCH_SIZE=1` initially on the Quadro P1000 with 4 GB VRAM.

## Run Face Analysis

Install the optional dependency first:

```bash
python -m pip install -r requirements/face.txt
```

Edit the `USER CONFIGURATION` section in `scripts/run_face_analysis.py` and run:

```bash
python scripts/run_face_analysis.py
```

Supported tasks are `detect`, `enroll`, `enroll_folder`, `identify` and `verify`. For folder enrollment, images placed directly in the selected folder use each filename as the person's name. Images in subfolders use the subfolder name as the person name.

RetinaFace loads when the backend is created. ArcFace is loaded only when an operation needs embeddings (`enroll`, `identify` or `verify`). The SQLite gallery is stored at `data/local/face_gallery.sqlite3`; model files are cached under `~/.cache/mavan-vision/face-analysis`. The similarity threshold is an initial value and should be calibrated on representative images before relying on identity decisions. The SQLite database contains biometric embeddings: keep it private, restrict access and do not commit it to Git.

The application logic in `face_analysis.py` knows neither FaceXLib nor SQLite. `FaceXLibBackend` can be replaced by another implementation of `FaceBackend`, and `SQLiteFaceGallery` can be replaced by another implementation of `FaceGalleryStore`.

## Run FastAPI

Start the API from the project root with one worker on the local GPU:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open:

```text
http://127.0.0.1:8000/docs
```

Endpoints:

- `GET /api/v1/health`
- `POST /api/v1/objects/detect-image` (multipart upload: JPEG, PNG or WebP)
- `POST /api/v1/faces/detect-image`
- `POST /api/v1/faces/enroll`
- `POST /api/v1/faces/identify`
- `POST /api/v1/faces/verify` (two image uploads)
- `GET /api/v1/faces/gallery`

The root `main.py` owns the application lifespan. It loads RF-DETR once when the worker starts. Face Analysis is initialized once, on the first Face Analysis request, so applications that only use Object Detection do not need FaceXLib installed or its models loaded. The FaceXLib backend and SQLite gallery are reused by later requests and closed during shutdown. GPU inference is serialized across RF-DETR and FaceXLib; however, model weights remain resident after each model has been initialized. On a 4 GB GPU, if memory is insufficient while using both features, try `MAVAN_VISION_MODEL_SIZE=nano` and `MAVAN_VISION_FACE_DETECTOR_NAME=retinaface_mobile0.25`. ArcFace weights are loaded lazily when enrollment, identification or verification first needs embeddings. Inference runs in a worker thread; model access is serialized inside each backend.

**GPU deployment:** start with one Uvicorn worker per GPU. Each worker loads its own model and consumes additional VRAM.

## Tests

Tests use fake detectors and do not download model weights or require CUDA:

```bash
pytest -q
```

Optional static checks:

```bash
python -m compileall -q main.py src scripts tests
ruff check main.py src scripts tests
```

## Extension rule

When replacing RF-DETR, implement `ObjectDetector` and update the adapter wiring. When replacing FaceXLib, implement `FaceBackend`; when replacing SQLite, implement `FaceGalleryStore`. The application use cases do not need to change. A different video-capture library can replace `open_camgear_source` in `video_source.py` without changing video orchestration.
