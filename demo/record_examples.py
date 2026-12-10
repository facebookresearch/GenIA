#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Record the bundled example scenes, for the demo app to replay.

    python demo/record_examples.py                       # every bundled scene of every mode
    python demo/record_examples.py --mode image --scene lab_duo
    python demo/record_examples.py --work-dir DIR --force
    python demo/record_examples.py --trim                # older recordings down to replay.KEEP

The shared demo package's ``genia_demo.record_examples`` (``submodules/genia-demo``) on this
method (``demo/method.py``); ``--help`` there.
"""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "submodules" / "genia-demo"))
from genia_demo.record_examples import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
