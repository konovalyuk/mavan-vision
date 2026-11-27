# Dependency groups

- `torch-cu126.txt`: the PyTorch/TorchVision wheels for the local Quadro P1000.
- `runtime-desktop.txt`: Image and Video Object Detection desktop runtime. It
  deliberately installs `opencv-python`, not `opencv-python-headless`.
- `web.txt`: optional FastAPI REST API dependencies.
- `dev.txt`: tests, linting, typing and HTTP test client.

Install the torch file first, then runtime-desktop. RF-DETR's `stream` extra
also installs `opencv-python-headless`; this project instead installs the
stream-related `mss` and `yt-dlp` dependencies explicitly so the desktop GUI
provided by `opencv-python` remains available. Do not install the two OpenCV
wheels together.
