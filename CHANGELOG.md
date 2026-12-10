<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

Changes since the initial release (October 8, 2026), newest first.

December 10, 2026

### Demo app (demo 4.1.0)

* Uploads take AVIF images too.
* Views (or a clip's frames uploaded as images) that differ in size are no longer refused:
  each is cropped at its centre to the views' median aspect ratio and resized to the
  smallest of their sizes, so SAM3 and the reconstruction get one size.

December 9, 2026

### Method

* `python -m genia.core.download_weights` fetches LoopMap too (gated: accept its licence at
  https://huggingface.co/facebook/loopmap).
* `THIRD_PARTY_LICENSES.md` lists LoopMap (FAIR Noncommercial Research License).

### Demo app (demo 4.0.0)

* ICP pose refinement ("Advanced", `demo/run_demo.py --icp`) is offered for clips too, which
  otherwise have no pose refinement; off by default, as before.
* "Full quality" is gone: every run takes the paper's 100 refinement iterations.
* "Test-time refinement" is off by default and shown beside the scene, not under
  "Advanced".
* LoopMap predicts the depth and cameras by default, map-anything for a clip: an "Advanced"
  menu, "Depth + cameras", picks the other. `demo/run_demo.py` follows (`--depth`).
* "Show intermediate results" is shown beside the scene, not under "Advanced"; unticked by
  default, as before.
* The 3D view opens framing the objects, not the whole depth cloud and the cameras: the
  preprocessing writes their extent beside its COLMAP model (`object_bounds.json`).
* The Low-VRAM menu is shown only with `demo/app.py --dev` (Auto otherwise).
* A long run's note suggests unticking test-time refinement only when it is ticked.
* genia-demo ed6b23d.

December 8, 2026

### Method

* Pose refinement optimises all objects together, in single images and multi-view scenes
  alike: one solver renders every object per view and fits one pose per object and
  timestamp, the other views of a timestamp derived from it through the cameras. Multi-view
  scenes used to refine one object after the other, and so did a single image refined before
  its canonical objects exist (the demo's photometric refine). The joint refine is faster
  for the same pose accuracy, and in a single image it also refines objects the per-object
  refine had left where pose init put them. Results of multi-view and single-image runs
  change; a monocular clip with canonical objects does not.
* FINETUNE keeps one pose per object and timestamp the same way: the reference view's pose
  is optimised and the timestamp's other views are derived from it.
* The ICP pose refine (`global_pose_refine` strategy `icp`, the `ours` pipeline's first
  refine) keeps a step only if it lowers the residual (Levenberg-Marquardt: a step that
  raises it is undone and retried damped), and no longer matches an object against surface
  another object hides in the view. Hollow, thin-walled objects it used to leave where pose
  init put them now refine, in about half the time. With predicted depth ICP makes poses
  worse than pose init, before and after this change.
* `pipeline.mv_shared_world_pose` is gone: the views of a timestamp always share one
  placement (a run overriding the key no longer composes). The pose refine optimises
  decoded poses on all data, as monocular runs did; multi-view runs optimised raw pose
  tokens, which gave the same poses.
* Appearance re-predicted after the pose refine is conditioned on the refined pose in every
  setting. Only multi-view runs with the photometric refine did so; single images, clips
  and the ICP refine re-predicted it from the pose before the refine. On the demo's
  examples: `lab_duo` 29.55 dB instead of 29.18 (input views), `camel` 22.72 instead of
  22.22, ICP `pablo` unchanged.
* `processing=loopmap`: LoopMap (facebookresearch/loopmap, `submodules/loopmap`; gated
  weights, accept their licence on Hugging Face) predicts the depth and cameras in place of
  map-anything, from the images alone (no GT prior; its depth has no metric scale). It sees
  map-anything's crop and size. `demo/run_demo.py --depth loopmap`, and with
  `demo/app.py --dev` a "Depth + cameras" menu (map-anything stays the default). On the
  demo's examples (input views): `lab_duo` 30.08 dB instead of 29.55, `camel` 22.72 -> 23.06,
  `pablo` (2 views) 26.49 -> 23.70.

December 5, 2026

### Method

* A run that fits its clip's ActionMesh meshes (`gt_shapes_inversion.fit_missing`) does so in
  GT_SHAPES_INVERSION, the step that reads them, after preprocessing; it used to fit them
  before any step. The fit's time and memory are that step's (its weights' loading aside),
  and a step restored from its cache fits nothing. ActionMesh's ~10 GB peak fits beside the
  backbone: the step peaks at 17 GB on a 16-frame clip. The meshes are the same.

### Demo app (demo 3.1.3)

* A new clip's motion is fitted inside the run, after its depth and cameras: the 3D view
  shows them within seconds rather than after the fit's minutes, and the status line says
  how far the fit is ("Tracking the clip's motion · step 2 of 6 · Object 1 · ActionMesh
  37%"). On the hosted demo, a run asks ZeroGPU for one GPU slot, fit included: the fit had
  one of its own, and the run's, asked for minutes later, could find no GPU free or fail
  with "Expired ZeroGPU proxy token".
* On the hosted demo, a run whose visitor token expired while it waited for its turn asks
  for its GPU as the app's instead of failing.
* The dynamic upload box says how a video becomes frames: 16, evenly spaced from its first
  frame to its last, at most 1024 px on the long side; frames uploaded as images, 16 to 31.

### Demo app (demo 3.1.2)

* On the hosted demo (ZeroGPU), a live run asks for its GPU as the visitor, as segmentation
  does: it asked anonymously, which puts a request last in ZeroGPU's queue, so on a busy
  ZeroGPU runs often ended with "No GPU is free at the moment" while segmentation worked.
* Typing the objects' names segments them once the typing pauses, and only when the names
  changed: each keystroke used to run SAM3 on a word not yet whole ("c", "ca", …), five GPU
  calls for "camel" instead of one. Clicks and uploads still update the masks at once.

### Demo app (demo 3.1.1)

* Gradio's usage telemetry is off: nothing about the demo goes to Gradio's servers.
* Nothing a visitor uploads or makes outlives 60 minutes: the clean-up checks every 5
  minutes (every 15 before, so up to ~75), and the footer says 60 min.

### Demo app (demo 3.1.0)

* A dynamic upload keeps only the objects visible in every frame of the clip, as its motion
  is fitted from every frame: an object seen in some frames only (often a stray detection,
  such as a bush beside a camel) is left out, which the live preview and the add both say
  ("A second “camel”, seen in 6 of 16 frames: left out"). It used to be kept, and the run
  then failed on it.
* The header links to the project page and the code, as pill buttons (icons only on a narrow
  window).
* On the hosted demo, a run expected to take over 5 minutes says so under "Reconstruct"
  before it starts, with what makes it long (its objects and views, test-time refinement, a
  clip's motion fitted first) and what to do instead: untick test-time refinement, or run
  the demo on one's own GPU (this README's Demo section). The estimate is fitted to the
  bundled examples' recordings (`run_estimate` in `demo/method.py`).
* Stop now stops a clip's motion fit (ActionMesh) on the hosted demo too, at its next step;
  it used to wait for the fit to end. The fit's GPU request grows with the clip's objects
  (a clip of several objects outran it).
* The SAM3 canvas fills its box, as the click position assumes, so a click lands where it
  was made on any window size.

December 4, 2026

### Method

* Shared-world pose refinement keeps the pose its best loss was evaluated at; it kept the
  pose one optimizer step later. Results change slightly.
* FINETUNE on a deforming object: the opacity anchor
  (`finetuning.invisible_opacity_anchor_weight`) holds only the Gaussians hidden in every
  frame of the deformed sequence, the set the visibility mask
  (`finetuning.token_grad_visibility_mask`) uses; it tested the undeformed shape. Static
  objects are unchanged.
* Less wasted work, same results: a render skips its depth channel when no loss term reads
  it; rendering guidance builds its per-frame thumbnails only when its plot is saved;
  FINETUNE copies its images and reads its gradient norms more cheaply; `shape_init` no
  longer runs an extra Stage-1 pass for a shape latent nothing reads; the shape-inversion
  statistics (a second decode of every frame) run only when the block saves metrics, and
  the Stage-1 trajectory history and the attention-bias debug capture only when their plots
  are saved.
* A dynamic run fits its ActionMesh meshes itself, in its own process, when the scene has
  none yet (`gt_shapes_inversion.fit_missing=true`, set by `demo/run_demo.py dynamic`):
  ActionMesh loads at start-up only for such a run (its load kept out of the timed blocks),
  fits, and is freed before SAM 3D Objects loads, so the two never share the GPU; the fit's
  time and peak memory are credited to GT_SHAPES_INVERSION in `timing.json`. A fit cut off
  part-way (meshes for some of the objects only) counts as missing and is redone.
  `run_demo.py` no longer runs `core/actionmesh_video.py` as a command of its own; the demo
  app still stages the fit first.
  The script can now be imported into another process: ActionMesh's paths, Hydra and logging
  no longer leak into it.
* ActionMesh's fit peaks at 10.4 GB of GPU memory instead of 18.7 GB, with the same meshes
  bit for bit (a 16-frame object on an RTX 4090, ~161 s as before): its idle models wait in
  page-locked CPU memory between its stages, and the Linear layers that only ever run under
  autocast are stored in bf16, the precision autocast casts them to anyway. Two passes
  with no effect on the result are gone from every attention call.
* ActionMesh's fit reports its progress (each object's first-frame shape, motion and meshes)
  as GenIA's progress lines; the demo app (`genia-demo`) now shows it before the run's first
  step, in the status line and the bar, where it showed none. ActionMesh takes the progress
  callback through our patch, `submodules/actionmesh.patch` (applied by `install.sh`, as
  SAM 3D Objects' is); an existing checkout applies it with
  `git -C submodules/actionmesh apply ../actionmesh.patch`.

### Demo app (demo 2.2.0)

* The page: the "Scene gallery" sits right under the header, one row scrolled sideways, with
  Single image, Multi-view and Dynamic as its tabs; a new upload joins it first. "Add your
  own" takes the selected scene's place while open (no scene is selected then), with a
  "Back to the scenes" button and a line of its own saying how adding goes, or why not.
* Masking an upload by clicks says which object the clicks edit ("Clicks edit", and a white
  outline on the image): a click on a found object, named or clicked, selects it and then
  every click refines it (add or carve a part, anywhere); "+ New object" starts another, and
  "Remove object" drops the selected one. A new object, once found, is selected.
* The progress bar no longer starts over for each object of a step: it counts the objects
  done, and never goes back.
* The status line's names for a run's steps are plainer ("Placing the objects in the scene"),
  and kept in `demo/step_labels.yaml`, to edit by hand.
* Errors say why in words: a failed run names its step and the cause (GPU time, quota or
  memory run out, no GPU free, a download or the disk), else the error itself. ZeroGPU
  stopping a run past its GPU time used to end in "Failed (exit code None)".
* A failed run offers "Send this error to the authors": the visitor may send its log and
  settings (never their images) by email, when the host names a mail server
  (`DEMO_REPORT_*` secrets, the genia-demo README); nothing is sent otherwise.
* The single image is uploaded as a file, as the views are, so a file that cannot be read
  is explained (JPEG, PNG or WebP) rather than failing with a bare "Error".
* On ZeroGPU, a run asks for GPU time by its number of objects (a scene of many objects
  outran the fixed request, and was stopped), and SAM3 for its prompts and frames (it asked
  for two minutes or more each time).
* "Show intermediate results" starts unticked: the 3D view shows the inputs, then the
  result (`demo/app.py --intermediate` ticks it). The background and the pose cubes load
  hidden in the 3D view (its Scene list shows them).

December 3, 2026

### GPU memory safety

* xformers' FlashAttention-3 is switched off on GPUs other than Hopper (A100, RTX 3090 or
  4090, ...) before SAM 3D Objects loads. With its windowed attention, the version xformers
  0.0.31 and 0.0.32.post2 bundle writes past one of its own buffers there, which can
  silently corrupt other data on the GPU: a wrong value, or a "CUDA illegal memory access"
  crash. FlashAttention-2 serves instead, so results may differ very slightly.

### Demo app

* Three more dynamic examples: DAVIS's `rhino`, `bear` and `cows` (demo 2.1.0).
* The interface is reworked (demo 2.1.0):
  * The header shows "GenIA" as on the project page, a gradient wordmark
    (`demo/brand.css`), which "Reconstruct" also takes; the accent is the logo's blue.
  * The selected scene's views are a grid of whole, numbered images ("frame 3") under one
    height, a click enlarging one; its objects are chips in their outlines' colours.
    "Reconstruct" follows right under it.
  * The settings show full quality, the menus and playback; the rest is under "Advanced",
    with shorter help. "No test-time refinement" is now "Test-time refinement", ticked.
  * The examples are a "Scene gallery" at the bottom, each name on its card, whole; its first
    card, "Add your own", opens a panel with the upload beside a larger view of SAM3's masks.
  * The 3D view fills the window and stays in place as the page scrolls; it has the
    panels' colour and shadow, follows the app's light or dark mode (no theme buttons of its
    own) and, before a run, asks to pick a scene.
  * A run's status names its steps ("Placing the objects · step 4 of 6") over one progress
    bar; its results are download buttons with their sizes, in a panel under it.
  * Fixes for phones and wide windows; no emoji in status lines.
* A clip's input cameras, images and depth clouds are one "frames" item in the 3D view with
  its own time slider, instead of the first and last frames. The demo caps the input depth
  cloud at 10000 points a frame for a clip and 100000 otherwise
  (`output.preprocessing_colmap_max_points`, new; 500000 by default).
* The 3D view is 3DView 2.0.2: a camera's image no longer shows through objects in front of
  it, and a clip's splats no longer flicker in playback where the browser has no WebGPU.
* A recording plays only for the scene inputs and settings it was made with, which it now
  stores (older recordings are not played); "Play recorded runs" is grayed out otherwise.
  Selecting a recorded example sets its settings (`method.RECORDED_OPTIONS`: "Full
  quality"); uploads keep the faster default.
* The list of published recordings is fetched once per process, not at every check.
* In a dynamic scene the 3D view's voxel grid now shows each frame's shape, the canonical one
  moved by ActionMesh's deformation (or, with SAM 3D per frame, the frame's own); it showed
  the canonical shape at every frame.
* The demo package's code comments were tidied.
* The demo's footer shows its version ("GenIA demo 1.0.0"), so a hosted copy's version can be
  told; `demo/space/VERSIONS.md` logs each version and has the rule for bumping it.

### Dynamic scenes

* An ActionMesh object keeps its size through the clip. Each frame's mesh is normalised to
  its own unit cube, so each frame's pose scale has to carry the frame's size, but FINETUNE
  gave every frame the first frame's scale: the object grew or shrank wherever its bounding
  box changed shape (the camel turning: +19% by its last frame). FINETUNE now learns one
  scale times each frame's mesh size relative to the first frame's, kept from loading the
  meshes (`canonical_mesh_per_frame_scale_ratios`): the camel's size now varies by 0.7%
  over its 16 frames instead of 6.7%, and FINETUNE's PSNR gain is +1.6 dB instead of +1.0.
  The voxel-grid previews scale each frame the same way.

### Depth

* The depth confidence filter has one threshold per depth backend:
  `processing.recon_confidence_min` is `{backend: value}` (map-anything's, 1.01, is the one
  calibrated), and `processing.recon_confidence_filter` (default off) turns it on. A backend
  with no calibrated threshold is not filtered, even with the filter on. The single value
  the key held before now raises, naming the new keys.
* The filter is on by default (`recon_confidence_filter: true`). With map-anything's edge
  mask alone, the background where the model is guessing hangs in space: lab_duo's curtain,
  really 2.4 m from the camera, spread from 2.5 to 5 m, and 1.9% of its background splats
  floated off in 110 clusters. The filter removes those pixels, at a cost of at most 0.3% of
  the objects' pixels on the demo scenes. Some real but dark background (curtains, walls)
  goes with them. `processing.recon_confidence_filter=false` restores the previous depth.
  The demo's examples are re-recorded with it.

### Security

* The demo app reads only JPEG, PNG and WebP images, Gradio's own decoding of an upload
  included: a file in another format (TIFF, BMP, PSD, PDF, ...) is refused before Pillow's
  decoder for it runs, where most of its security fixes land. The upload dialogs offer
  those three formats (and videos, for dynamic scenes).
* Dependencies with security fixes: `lightning` 2.6.6, `hydra-core` 1.3.8, `accelerate`
  1.16.0, `orjson` 3.13.0, `requests` 2.34.2, and `setuptools` 81.0.0 (the last to ship
  `pkg_resources`, which SAM3 imports). Pillow's, Gradio's and transformers' fixed versions
  need one another's (Pillow 13 needs Gradio 6, which needs a `huggingface-hub` that
  transformers 4 does not accept): they come together, later.

December 2, 2026

### Demo app: its own repository, shared with genia's follow-up

* The app (`demo/app.py`'s code, `demo/record_examples.py`'s and `demo/ui/`) moved, unchanged,
  into the package `genia_demo`, the submodule `submodules/genia-demo`
  ([genia-demo](https://github.com/s-esposito/genia-demo)), which genia's follow-up runs too.
  GenIA's side stays in `demo/method.py`; the package's README lists what it reads there.
  `python demo/app.py` and `python demo/record_examples.py` run as before. An existing
  checkout needs `git submodule update --init submodules/genia-demo`.
* The app is light or dark as the browser is, and on the Hugging Face Space as the site is,
  with the 3D view following it (it was dark only).
* A visitor's folder untouched for an hour, running nothing, is deleted, as is Gradio's copy
  of their files (checked every 15 min): a tab closed without the app hearing of it no longer
  leaves the visitor's data until a restart. The page's footer says what happens to it: never
  recorded, deleted when the page closes, at the latest ~75 min after its last use.
* On ZeroGPU, a live run that asks for more than 6 minutes of GPU time (multi-view, dynamic,
  or full quality) says so first, and that ZeroGPU's daily limit per visitor may refuse it.
* A recorded example's note no longer says how long its live run took.
* The sweep of idle visitors' folders no longer stops for good when a tab closes during it.
* The demo app's code checks that paired lists match (`zip(strict=True)`) and keeps the cause
  of an error it re-raises.

### Demo app: dynamic scenes, live masks, faster runs, visitors in parallel

**Adding your own scene**

* SAM3's masks show as you prompt, on every view or frame of the upload (~1 s an image on an
  RTX 4090 once SAM3 is loaded, ~4 s a 16-frame clip), with a line saying what was found
  ("2 objects: owl · statue", each in its colour), that nothing was, or what it waits for.
* Names and clicks together, on any view: the name box (empty at first) finds objects by
  name; a click **Adds** (joins the part under it to an object, or starts a new one),
  **Carves** (cuts the part under it out of an object) or **Removes** a found object;
  **Undo** steps back through all three. In multi-view and dynamic scenes, a click on a
  view in the strip makes it the one prompted on.
* **Add to scenes** (was "Segment and add") is usable once the upload is read; then the
  panel folds and empties, and the new scene is selected above.
* Uploaded views are turned upright by their EXIF orientation (a phone photo was read
  sideways in multi-view uploads).

**Waiting and speed**

* Only GPU work takes turns, and the app says so ("Waiting for the GPU…", which **Stop**
  ends); replays, picking a scene and the rest never wait (before, every request queued
  behind any live run). Where the GPU has room (40 GB, or the ZeroGPU Space) a segmentation
  no longer waits for a live run, and on ZeroGPU two live runs go at once
  (`GENIA_DEMO_RUNS`).
* Shorter runs (a single object on an RTX 4090: ~2:10 to ~1:15): FINAL writes only what the
  app shows (the world splats and background, `poses.json`: 17.5 to ~2 s); map-anything waits
  in CPU memory between runs on a GPU without room to keep it (new
  `processing.park_recon_model`: ~1 s back instead of a ~15 s load); and the demo
  (`run_demo.py`, and so the app) skips the final pose refinement (`global_pose_refine_2`),
  FINETUNE already refining each object's pose.
* **Show intermediate results** (a run option, on by default; `--no-intermediate` makes it
  off): off, the 3D view shows the inputs, then the result, and the run writes no previews.

**Dynamic scenes, in the app and on the Space**

* The bundled clips and uploaded ones (frames, or one video sampled to 16 frames). An
  **Appearance** menu: **Canonical** (one appearance fused over the clip onto ActionMesh's
  deforming shape; the default) or **Per frame** (`run_demo.py --per-frame-appearance`);
  beside **Shapes**: ActionMesh, or SAM 3D per frame.
* ActionMesh's fit runs the first time a scene is run: in a process of its own (which
  **Stop** reaches), or on ZeroGPU inside a GPU call. It no longer loads its background
  removal (RMBG-1.4) nor fetches its weights: every frame given to it carries its mask.
  `install.sh` installs `diso`, which ActionMesh imports (dynamic scenes failed without it).
* A clip's 3D tracks are written again (they waited on `output.save_renders`); its background
  comes from its first and last frames (new `output.world_background_timestamps`: every frame
  of a 16-frame clip gave 1.9 M splats of one backdrop); its per-frame splats download as one
  zip.

**FINAL**

* Every output has its own flag, so a host shapes FINAL to what it reads. New:
  `output.save_final_colmap` (FINAL's `colmap/`; PREPROCESSING's, which the 3D view reads,
  stays with `save_colmap`), `save_world_background`, `save_final_state` (`final.pt`),
  `save_poses` (`poses.json` without a PLY or mesh export), `save_keyframe_renders` and
  `save_canonical_renders` (both default to `save_renders`), `save_timing_plot`. The
  defaults write what FINAL wrote before.

**The ZeroGPU Space**

* **Stop** ends a live run within seconds (it did nothing there): an in-process run watches
  a stop file of its own (`progress.watch_stop_file`), which reaches the process ZeroGPU
  forks for each GPU call, and which is checked before every block and FINAL as well as in
  the loops.
* The ungated model weights come with the Space's build (`preload_from_hub`, written by
  `build_zerogpu.py` from what `download_weights` fetches), not at each start (the gated
  ones still do: the build has no token). map-anything is built without the ImageNet DINOv2
  weights its checkpoint replaces (an identical model), so 4.2 GB are no longer fetched.
* The CUDA wheels cover sm_89, sm_90 and sm_120 (ZeroGPU has served the Space both an H200
  and an RTX Pro 6000); `diso` is one of them.
* Recordings keep only what the app shows (`replay.KEEP`, and of a clip's per-frame COLMAP
  models the first and the last, the ones the 3D view loads); `record_examples.py --trim`
  applies it to older recordings.

**Fixes**

* A run stopped during SAM 3D's sampling left its generators patched, and every later run in
  the process failed: they are restored.
* SAM3 propagates from the view prompted on in one session per direction: a session's second
  pass found nothing, which left the first view of a multi-view upload without masks.
* A page left open while the app restarted failed with "This page has no session": the
  session now comes with each request.
* Every click on the view counts (one made while the last was pending was dropped).
* No `Image.fromarray(..., mode=...)`, which Pillow 13 removes.
* No log line for `pipeline.mv_shared_world_pose` on monocular data, where it is turned off
  as a no-op.

December 1, 2026

### Demo app: visitors' data stays in their session; recordings on Hugging Face

* What a visitor makes (uploads, SAM3's masks, runs, examples included) goes into a folder of
  their session, is listed only to them, and is deleted when the session ends; Gradio's own
  copies of uploaded and served files are deleted after an hour. **Stop** stops only the
  visitor's own run. The Space keeps nothing on persistent storage.
* The recorded examples are published in the demo's Hugging Face Space (`replays/`, written by
  `demo/space/build_zerogpu.py --replays`) and fetched from there; Google Cloud Storage is no
  longer used (`demo/space/replays_gcs.py` removed).
* The `sloth` example is removed (no public licence); `run_demo.py image` defaults to `lab_duo`.
* The ZeroGPU Space leaves ActionMesh out (no dynamic scenes there) and installs exactly
  pytorch3d, gsplat, nvdiffrast and fused-ssim as prebuilt wheels (at start, from `app.py`).
  It runs on ZeroGPU: open3d's CPU build (the CUDA build starts CUDA on import, outside a GPU
  call), xformers without FlashAttention-3 (it fails on the Space's H200), and the in-process
  app's SAM3 is the single-GPU predictor, built with its rotary tables on the CPU.
* No GPL dependency: PLY files are written and read by GenIA's own `genia.core.utils.ply`
  (byte for byte what `plyfile` wrote); SAM 3D Objects' mesh post-processing, which GenIA
  never runs, imports `pymeshfix` and `igraph` only when called (`sam-3d-objects.patch`); and
  `plyfile`, `pymeshfix`, `igraph` and `pillow-heif` leave `requirements.txt`. `install.sh`
  replaces an earlier version of the patch when updating.

November 25, 2026 (second update)

### Demo 3D view on 3DView 2.0; a clear error for a shadowed SAM 3D Objects

* The demo's 3D view runs 3DView 2.0 (its new interface: icon rail, Scene list, Inspector).
  The page drives it through 3DView's own configuration and messages instead of its
  interface's elements.
* `python -m genia.core` (and so `demo/run_demo.py` and the demo app) stops at once, saying
  why, when the `sam3d_objects` it would import is not the checkout's patched
  `submodules/sam-3d-objects`: an unpatched SAM 3D Objects installed in the environment
  shadows it and fails on `utils3d` imports the patch fixes
  ([#6](https://github.com/facebookresearch/GenIA/issues/6)).
* `demo/space/build_zerogpu.py`: the files of a ZeroGPU Space (the app in-process, with prebuilt
  CUDA wheels), beside the Docker ones.

### Fixes

* A recorded example plays only when every run option is at its default (what it was recorded
  with); ticking "Full quality" no longer plays the default run's recording.
* The demo app starts where a `spaces/` folder is on the Python path (a checkout's Space
  files): ZeroGPU is now told by `spaces.GPU` existing, not by `import spaces` working.
* `LIDRA_SKIP_INIT` is no longer set anywhere: since the `sam3d_objects` patch (October 28) it
  changes nothing.

November 25, 2026

### Demo app: recorded examples for everyone, the 3D view always built

* The recorded examples are published, and the app fetches an example's recording the first
  time it plays it (~50-150 MB; `GENIA_REPLAYS_URL`, empty for none), so **Play recorded runs**
  works on any install. `demo/record_examples.py` still records them anew.
* `install.sh` installs Node 22 from conda-forge into the environment when the system has no
  Node >= 22, so the demo's 3D view is always built.

November 24, 2026

### Demo app: reconstruct in the browser, and watch it happen

`python demo/app.py` is a Gradio app over `demo/run_demo.py`'s recipe (`--dev` adds the log).

* Single image and Multi-view modes, from the bundled scenes or an upload masked with SAM3
  (name the objects, or click them on the first view).
* A live 3D view (3DView): the input cameras and depth, each object's voxel grid and pose cube
  moving as the poses are optimised, its Gaussians as soon as they exist (on pablo the first
  at ~1 min), then the final mesh, Gaussians and background. One progress bar per loop and per
  object.
* Fast by default: FINETUNE 40 iterations instead of 100 (35-64% less time on the bundled
  scenes, meshes within a rerun's difference, 0.6-1.5 dB lower input-view PSNR) unless
  **Full quality** is ticked; **No test-time refinement**, **ICP pose refinement** and
  **Low-VRAM mode** (auto below 44 GiB free) are options.
* A warm worker keeps the models loaded between runs (preprocessing ~1 s after a click
  instead of ~37 s). Recorded examples (`demo/record_examples.py`) replay a full-quality run
  in ~15 s without a GPU; untick **Play recorded runs** to run one live.
* `--in-process` runs the method in the app's process for a ZeroGPU Space, one GPU call per
  live run. A Space for the app is in `demo/space/` (not published yet).
* Everything method-specific is in `demo/method.py`.

### Demo command line

* `demo/run_demo.py --data-root <dir>` reads scenes outside the checkout.
* `--low-vram` fits a 24 GB GPU (peak ~16 GB: sloth 221 s, pablo 521 s on an RTX 4090); on
  by itself below 44 GiB free, `--no-low-vram` keeps the previous behaviour.

### Pipeline

* `GENIA_PROGRESS=1` prints machine-readable progress (`@@progress {"task", "n", "total"}`,
  per object; `core/utils/progress.py`), and `progress.request_stop()` ends a run in the same
  process. `GENIA_LIVE_POSES=1` streams each object's world placement to `live_poses.json`
  while poses are optimised (static scenes). Without the variables nothing changes.
* `output.save_previews` writes only the 3D-view previews (voxel grids, per-object Gaussians,
  pose cubes): a multi-view run ~40% faster (pablo 412 s → 240 s). The voxel grid replaces
  the marching-cubes `coarse_shape/` preview, and with it the `diso` dependency.
* `processing.keep_recon_model` keeps map-anything loaded for the next run in the process.
* `processing.block_cache_keyed` names each block's cache after the config it depends on, so
  a resumed run re-runs only the blocks whose settings changed (a new FINETUNE iteration
  count re-runs FINETUNE and GLOBAL_POSE_REFINE_2). Both off by default.

### Python 3.12 and torch 2.8

* `install.sh` builds on Python 3.12, torch 2.8.0 / torchvision 0.23.0 (CUDA 12.8; was 3.11,
  2.7.1), xformers 0.0.32.post2, Open3D 0.19.0. Same results within run-to-run spread, same
  speed (sloth, lab_duo, pablo at the paper settings: meshes 0.2-0.3% Chamfer from the torch
  2.7 runs, where another seed moves pablo's by 0.8-0.9%). Runs are not bit-identical even
  with the same seed. Rebuild an existing environment to update.

### New submodules

* SAM3 (`submodules/sam3`, gated weights via `download_weights`, `--no-sam3` skips them) and
  3DView (`submodules/3DView`, built by `install.sh` with Node >= 22); both in
  `THIRD_PARTY_LICENSES.md`.

November 17, 2026

### Pixel alignment: half-pixel offsets fixed

The camera intrinsics follow gsplat's convention (pixel `i` spans `[i, i + 1)`, its centre at
`i + 0.5`; a centred camera has `cx = W / 2`), but several steps treated pixel `i` as sitting
at `i`. Each put the geometry or the targets up to half a pixel off the image they belong to.
Now:

* Pointmaps unproject each pixel through its centre (`depth.pinhole_xy`), and projected
  points are looked up in the pixel they fall in (`floor`, not `round`): FINAL's track
  occlusion test, the co-visibility masks, the visibility voxel lookup and FINETUNE's
  occlusion test.
* Map-anything recovers its intrinsics on the integer pixel grid: its predicted K is moved
  half a pixel into the convention above, and GT intrinsics handed to it are moved back.
* `dataset.downscale_factor`: the strided K is `cx' = (cx - 0.5) / d + 0.5` instead of
  `cx / d` (a third of a pixel off at `d = 3`).
* Resized masks and GT depth use the centre-aligned nearest resize (`cv2.INTER_NEAREST_EXACT`,
  torch `nearest-exact`), as the image's area/linear resize is; plain nearest sat half a pixel
  off it. Same in rendering guidance at `rendering_guidance_resolution_scale > 1` and in the
  depth-to-render grid match.
* The crop to the reconstruction backend's input scales K per axis by the size the image was
  actually resized to (its sides are rounded down), and the native-resolution K is derived
  through the stride, crop and cap that made its pixels.
* OursActionBench: its images were rendered with the principal point at the image centre,
  so its K now has `cx = W / 2` (`camera.json` stores `(W - 1) / 2`, the same point in the
  integer convention).
* Exported 2D tracks record the per-axis crop scale (`crop_scale_xy`).

The map-anything result cache and the shape cache are keyed anew, so cached results from
before this change are recomputed.

November 12, 2026

### Faster appearance stage, same results

Speed-ups that compute the same thing as before: bit-identical, identical, or equal up to
fp16 rounding (no larger than the difference between two runs of the previous code). On a
4-view, five-object scene (A100) the appearance block (`appearance_init_2`) takes about 90 s
instead of 190-240 s, and reconstruction compute drops by about 15%; scores (PSNR, LPIPS,
DreamSim, F-score) and peak GPU memory are unchanged.

* Visibility attention bias: the bias is no longer materialized as a dense
  `(views, 1, voxels, 5496)` tensor, which kept xformers off FlashAttention. The cross-attention
  now runs as two FlashAttention calls plus one Triton kernel that applies the same bias in
  closed form (PyTorch's memory-efficient kernel below sm80). Needs the updated
  `submodules/sam-3d-objects.patch`; an existing checkout re-applies it with
  `git -C submodules/sam-3d-objects checkout -- . && git -C submodules/sam-3d-objects apply ../sam-3d-objects.patch`.
* Attention-bias masks are built from flat arrays on the GPU, without per-voxel Python loops.
* Multi-view appearance stage: the classifier-free-guidance unconditional pass runs once per
  step instead of once per view (its input is the same for every view).
* Rendering guidance decodes the Gaussians once per ODE step at every
  `rendering_guidance_microbatch_size`; the chunks only split the renders and losses. Each
  view's camera-space Gaussians are computed once per step and shared by the visibility pass
  and the loss render. A mask's signed distance transform is computed only when
  `silhouette_sdt_weight > 0`.
* Visibility: PyTorch3D's binned rasterizer with a per-bin face budget that cannot overflow,
  and voxel-to-pixel maps from one sort instead of a scan per voxel.
* Shape inversion (one sample at a time): the decoder runs channels-last.
* Image loading: mask ids found by histogram; RGB/RGBA/gray PNGs decoded with OpenCV
  (palette masks stay on PIL).
* Diagnostic plots (attention-bias panels, guidance error maps) are drawn from thumbnails.

November 3, 2026

### Lower GPU memory for the SAM 3D backbone

* The SAM 3D backbone now loads with the Linear/Conv weights of its two generators and image
  encoders stored in fp16 (they already computed in fp16 autocast), one shared DINOv2 instead of
  four identical copies, and SAM 3D's bundled MoGe depth model kept on the CPU until it is called.
  Memory after loading drops from 13.0 to 5.9 GB; a 4-view, five-object run peaks at
  25.2 GB instead of 32.2 GB, with the same results (shape stage bit-identical, appearance stage
  within run-to-run noise) and the same run time.

November 2, 2026

### mvsynth at 1280x960

* `dataset=mvsynth` loads at 1280x960 by default (`downscale_factor: 3`); earlier runs used the
  3840x2880 masters.

October 30–31, 2026

### Native-resolution conditioning and supervision (opt-in)

Both are off by default, so results match the initial release unless they are turned on.

* `processing.native_conditioning=true`: SAM 3D's shape and appearance stages are conditioned on
  the frame's native pixels over the same field of view as the depth backend's crop, instead of
  the ~518 px crop. A no-op where nothing was cropped (`processing=ground_truth`).
* `processing.native_supervision=true`: the RGB, mask and intrinsics targets of refinement,
  FINETUNE and Stage-2 rendering guidance at the same native pixels; depth and normal terms stay
  on the crop's grid.

October 28, 2026

### Fixes

* `sam3d_objects` imports without `LIDRA_SKIP_INIT`: the patch drops an upstream startup import
  this repository does not ship.

October 27, 2026

### mvsynth dataset, denser multi-view background

* `dataset=mvsynth`: a loader for synthetic multi-view, multi-object scenes with ground-truth
  depth, intrinsics and cameras (the `mvcustom` layout plus a `gt/` folder; the scenes are not
  distributed).
* Multi-view fused background: when the views' backgrounds exceed the point budget, each view is
  now subsampled by a pixel stride, with each kept splat covering the pixels it stands for,
  instead of a random subset of single-pixel splats, which at high resolution left a
  near-transparent speckle.

October 25, 2026

### Precomputed geometry, host integration, FINETUNE pose fix

* `processing=precomputed`: read per-frame depth, intrinsics, valid mask, camera and cropped image
  from an `.npz` written by another tool, so reconstruction backends this repository does not ship
  can feed the pipeline (`processing.precomputed_geometry`, `processing.precomputed_model`).
* The shape cache is off by default (`shape_cache_dir: null`; set it to `cached_shapes` to enable).
* `run_blocks`: preprocessing and the block loop without the final export, for a host that runs
  its own.
* Fix: on multi-view runs, the pose update from FINETUNE was discarded by the following global pose
  refinement, which restarted from raw pose tokens FINETUNE had left unchanged; the tokens are now
  re-synced.

October 8, 2026

### Initial code upload

* Uploaded initial codebase after arxiv submission.
