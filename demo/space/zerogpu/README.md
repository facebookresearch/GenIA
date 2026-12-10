---
# Copyright (c) Meta Platforms, Inc. and affiliates.
title: GenIA
emoji: 🧸
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 5.49.0
python_version: 3.12
app_file: app.py
# The ungated model weights come with the build (build_zerogpu.py adds preload_from_hub);
# the gated ones (SAM 3D Objects, SAM3, LoopMap: ~22 GB) download at the first start, with the
# HF_TOKEN secret of an account granted all three.
startup_duration_timeout: 1h
pinned: false
license: cc-by-nc-4.0
short_description: Generative 3D reconstruction from one or a few photos
---

# GenIA: Generative Reconstruction with Test-Time Input Alignment

Reconstruct the objects in one photo, in a few photos of one static scene, or in a short
clip of a moving object: what the photos see is reconstructed, what they don't is
generated. Pick an example (it plays a recorded run, no GPU needed) or upload your own
photos or clip, and name or click the objects to reconstruct.

[Project page](https://facebookresearch.github.io/GenIA/) ·
[Paper](https://arxiv.org/abs/2610.12388) · [Code](https://github.com/facebookresearch/GenIA)

A live run takes a few minutes of GPU time, which counts against your daily ZeroGPU quota.
Your photos and results stay in your session: no one else sees them, and they are deleted
when you close the page. The demo is free, noncommercial and for research only
(CC-BY-NC-4.0).
