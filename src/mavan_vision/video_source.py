"""CamGear adapter for frame-by-frame video capture."""

from __future__ import annotations

import os
import ssl
from typing import Any


def _configure_ssl() -> None:
    paths = ssl.get_default_verify_paths()
    if paths.openssl_cafile_env and paths.cafile:
        os.environ.setdefault(paths.openssl_cafile_env, paths.cafile)
    if paths.openssl_capath_env and paths.capath:
        os.environ.setdefault(paths.openssl_capath_env, paths.capath)


def open_camgear_source(
    source: str,
    *,
    stream_resolution: str = "720p",
    capture_fps: int = 30,
    logging: bool = True,
) -> Any:
    """Open a local file or network URL. CamGear can be replaced independently."""

    _configure_ssl()
    from vidgear.gears import CamGear

    is_url = source.startswith(("http://", "https://", "rtsp://"))
    options = {"STREAM_RESOLUTION": stream_resolution, "CAP_PROP_FPS": capture_fps}
    return CamGear(
        source=source,
        stream_mode=is_url,
        logging=logging,
        **(options if is_url else {}),
    ).start()


_configure_ssl()
