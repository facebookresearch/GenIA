<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Versions of the hosted demo

The demo's footer shows its version ("GenIA demo 1.0.0"), so you can tell which one a host
runs. It is the newest `## ` heading below: `demo/method.py` reads it from this file.

## Rule

Every update of the Hugging Face Space gets a new version, with its entry here, committed
before the Space is pushed. Pick the highest that applies:

- **Major** (`2.0.0`): what the method produces changes (a new GenIA version), or something
  visitors could do is gone (a mode, an option, an example).
- **Minor** (`1.1.0`): visitors can do something new (a mode, an option or menu choice, an
  example scene, a download).
- **Patch** (`1.0.1`): anything else: a fix, re-recorded examples, dependency or security
  updates, wording.

A Space update that changes only the recordings still bumps the version: push this file
with them (`genia/demo/space/VERSIONS.md`), or the footer keeps the old number.

## 4.1.0

December 10, 2026. Uploads take AVIF images too. Multi-view scenes (and clips uploaded as
images) whose images differ in size are no longer refused: each image is cropped at its
centre to one shape and resized to one size.

## 4.0.0

December 9, 2026. LoopMap predicts the depth and cameras, map-anything for a clip (the
other under "Advanced", "Depth + cameras"); the objects' poses are refined together, in every setting; "Full quality"
is gone (test-time refinement, off by default, always runs the paper's settings); ICP pose
refinement, under "Advanced", is offered for clips too; "Show intermediate results" is
among the main settings and the Low-VRAM menu only in `--dev`; the 3D view opens framing
the objects. The examples are recorded again.

## 3.1.3

December 5, 2026. A new clip's motion is fitted after its depth and cameras, which the 3D
view shows first, with the fit's progress in the status line; one ZeroGPU request per run
(no "Expired ZeroGPU proxy token"); the dynamic upload box says how a video becomes frames.

## 3.1.2

December 5, 2026. A live run asks ZeroGPU for its GPU as the visitor (it asked anonymously,
last in the queue, and often found no GPU free); typed names are segmented once the typing
pauses, not at each keystroke.

## 3.1.1

December 5, 2026. Gradio's usage telemetry off; nothing a visitor uploads or makes outlives
60 minutes (the footer said ~75).

## 3.1.0

December 5, 2026. Links to the project page and the code in the header; a long run is
announced before it starts, with what to change or how to run the demo locally; Stop stops a
clip's motion fit; SAM3 clicks land where they are made on any window size; a dynamic upload
keeps only the objects visible in every frame (the others are left out, and it says so).

## 3.0.0

December 4, 2026. What GenIA produces changes: on a moving object, test-time refinement's
opacity anchor follows the object's motion, and multi-view pose refinement keeps the pose
it scored best. Fitting a new clip's motion (ActionMesh) shows its progress, and needs
about half the GPU memory. Every example re-recorded.

## 2.2.0

December 4, 2026. The scene gallery under the header, its tabs the modes; "Add your own" in
the selected scene's place, with a Back button. Masking by clicks: the object the clicks
edit is chosen and shown ("Clicks edit", "+ New object", "Remove object"), so a named object
can be refined by clicking. Errors say why in words (a run stopped past its GPU time
included), and a failed run can be reported by email if the visitor chooses; a run's GPU
request grows with its objects. The progress bar counts the objects
of a step. "Show intermediate results" starts unticked; the background and pose cubes load
hidden.

## 2.1.0

December 3, 2026. Three more dynamic examples: `rhino`, `bear` and `cows`. A reworked
interface: a scene gallery with an "Add your own" card, a shorter settings panel, a 3D view
that fills the window and plays a clip's input frames, plain progress and download buttons.
Recordings play only with the settings they were made with.

## 2.0.0

December 3, 2026. What GenIA produces changes: its depth confidence filter is on by default,
so the background behind the objects no longer hangs in space where map-anything was
guessing (lab_duo's curtain). Every example re-recorded with it.

## 1.0.0

December 3, 2026. The first versioned build: GenIA's December 3 update (voxel grid per
frame in dynamic scenes, dynamic objects that keep their size through the clip, JPEG/PNG/WebP
uploads only, dependency security updates), its dynamic examples re-recorded, and the
version in the footer.
