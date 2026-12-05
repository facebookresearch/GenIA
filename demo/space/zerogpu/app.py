# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The GenIA demo on a ZeroGPU Space: fetch the model weights, then serve ``demo/app.py``
in-process (``--in-process``: on ZeroGPU a GPU exists only inside ``spaces.GPU`` calls, in
the app's own process).

The Space's tree (``demo/space/build_zerogpu.py``): this file at its root, GenIA's checkout
in ``genia/``, its compiled extensions as wheels in ``wheels/``, the examples' recordings in
``replays/``. The wheels are installed here, at start: the Space's build installs
``requirements.txt`` before the tree is in place. GenIA and the submodules it installs with
``--no-deps`` (map-anything, SAM3) are put on the import path here instead, so pip never
resolves their dependencies. The gated weights need the Space secret ``HF_TOKEN`` (a read-only token).
"""
import spaces  # noqa: F401 - first: ZeroGPU sets up its CUDA emulation before torch loads

import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GENIA = ROOT / "genia"
PATHS = [ROOT, GENIA / "demo", GENIA / "submodules" / "map-anything",
         GENIA / "submodules" / "sam3"]
sys.path[:0] = [str(p) for p in PATHS]
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [*map(str, PATHS),
                                                         os.environ.get("PYTHONPATH")]))

subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
                *map(str, sorted((ROOT / "wheels").glob("*.whl")))], check=True)

# The app's work dir: temporary, never persistent storage. Visitors' uploads and runs live in
# per-session folders under it, deleted when the session ends (demo/app.py). The recorded
# examples are the Space's own (replays/, from build_zerogpu.py): read in place, none fetched.
WORK = Path(tempfile.mkdtemp(prefix="genia_demo_"))
(WORK / "replays").symlink_to(ROOT / "replays", target_is_directory=True)
os.environ["GENIA_REPLAYS_URL"] = ""
subprocess.run([sys.executable, "-m", "genia.core.download_weights"], check=True)

# xformers takes its FlashAttention-3 kernels on the Space's Hopper GPU (an H200 slice), where
# they fail ("invalid argument"); its FlashAttention-2 ones serve SAM 3D Objects instead.
from xformers.ops.fmha import dispatch  # noqa: E402

dispatch._set_use_fa3(False)

sys.argv = [str(GENIA / "demo" / "app.py"), "--in-process", "--work-dir", str(WORK)]
runpy.run_path(sys.argv[0], run_name="__main__")
