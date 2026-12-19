"""
ivrit - Python package providing wrappers around ivrit.ai's capabilities
"""
from __future__ import annotations

import os

# cuDNN keeps an execution plan per input shape in host memory, and every segment the ivrit
# diarization engine embeds has a length of its own: uncapped, a long-running process that
# diarizes grows by gigabytes a day. 200 plans hold a few segment lengths' worth, so memory
# stays flat while embeddings keep cuDNN's speed. PyTorch reads this once, at the process's
# first cuDNN convolution, so it is set here, before anything in ivrit can run one; a value
# the process already set wins.
os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "200")

from importlib.metadata import version, PackageNotFoundError
try:
    __version__ = version("ivrit")
except:
    __version__ = 'dev'

from .audio import load_model, TranscriptionModel, TranscriptionSession, FasterWhisperModel, StableWhisperModel, WhisperCppModel, RunPodModel
from .types import Segment

__all__ = ['load_model', 'TranscriptionModel', 'TranscriptionSession', 'Segment'] 
