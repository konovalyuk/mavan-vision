"""Serialize inference across models sharing the same local GPU."""

import threading

MODEL_LOCK = threading.RLock()
