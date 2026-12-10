#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The demo app: pick or upload a scene, mask its objects with SAM3, reconstruct it.

    python demo/app.py                    # http://127.0.0.1:7860
    python demo/app.py --dev              # also the step table, the log, the run's files and
                                          # the Low-VRAM menu
    python demo/app.py --share            # also a public Gradio link
    python demo/app.py --work-dir DIR     # sessions and recordings (default: results/demo_app)
    python demo/app.py --in-process       # the method in this process (ZeroGPU), no worker
    python demo/app.py --intermediate     # "Show intermediate results" ticked (a run option)

The app is the shared demo package ``genia_demo`` (``submodules/genia-demo``, its README);
the method it runs is ``demo/method.py`` beside this file, which it imports as ``method``.
"""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "submodules" / "genia-demo"))
from genia_demo.app import main  # noqa: E402

if __name__ == "__main__":
    main()
