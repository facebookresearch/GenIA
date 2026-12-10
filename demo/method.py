# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The method the demo app runs: everything the shared app (``genia_demo``,
``submodules/genia-demo``, whose README lists what it reads here) needs that is GenIA's.

The app runs ``ENTRY`` in a warm worker (``genia_demo/ui/worker.py``) with ``run_overrides``, the
recipe ``ROOT/demo/run_demo.py <mode> --data-root DIR --scene NAME [--low-vram |
--no-low-vram] [option args] RUN_ARGS output.output_dir=RUN_DIR`` would run, and shows
``ROOT/demo/data`` as its example scenes. Another method with that same ``demo/`` layout
(GenIA's follow-up) gets the app the same way: the submodule, ``demo/app.py``'s few lines,
and its own version of this file.
"""
import json
import os
import re
from pathlib import Path

import yaml

import run_demo   # beside this file: the recipe
from genia.core.manifest import BLOCKS

#: The method's repository root (``demo/run_demo.py`` and ``demo/data`` live under it).
ROOT = Path(__file__).resolve().parents[1]

NAME = "GenIA"
TITLE = "GenIA Generative Reconstruction with Test-Time Input Alignment"
#: The part of ``TITLE`` the header styles as a logo (``span.title-brand``), and its style.
BRAND = "GenIA"
BRAND_CSS = (Path(__file__).resolve().parent / "brand.css").read_text()
#: The hosted demo's version, shown in the footer: ``space/VERSIONS.md``'s newest entry,
#: where the rule for bumping it is.
VERSION = re.search(r"^## (\d+\.\d+\.\d+)", (ROOT / "demo" / "space" / "VERSIONS.md")
                    .read_text(), re.M)[1]
#: Links in the header, ``(label, url)``.
LINKS = (("Project page", "https://facebookresearch.github.io/GenIA/"),
         ("Code", "https://github.com/facebookresearch/GenIA"))
#: How to run the demo on one's own GPU: a long run on the hosted demo points here.
LOCAL_DEMO_URL = "https://github.com/facebookresearch/GenIA#-demo"


def long_run_tip(overrides) -> str:
    """What makes a long run shorter, said in its note (a sentence's start, capitalised):
    unticking test-time refinement, when it is on."""
    return ("" if "finetuning=none" in overrides
            else "Untick **Test-time refinement** for a much faster run")


#: ``run_demo.py`` settings the app offers, with their header labels. A mode other than
#: ``image`` takes several views (``dynamic``: the frames of a clip).
MODES = {"image": "Single image", "multiview": "Multi-view", "dynamic": "Dynamic"}
#: Settings the app offers only with ``--dev``: none now (dynamic scenes, whose shapes
#: ActionMesh fits, were one).
DEV_MODES = {}
#: A video uploaded in ``dynamic`` is sampled to this many frames: ActionMesh's fewest, the
#: bundled clips' length (31, its most, runs SAM 3D's per-frame shapes out of a 24 GB GPU).
CLIP_FRAMES = run_demo.ACTIONMESH_FRAMES[0]
#: The frames a clip uploaded as images may have: ActionMesh fits 16 to 31.
CLIP_FRAME_RANGE = run_demo.ACTIONMESH_FRAMES

#: Run options shown as checkboxes: (label, info, arguments added to ``run_demo.py`` when
#: ticked, and when not). FINETUNE always runs the paper's 100 iterations.
OPTIONS = (
    ("Test-time refinement", "Fits the result to your images; off is quicker.",
     [], ["finetuning=none"]),
    ("ICP pose refinement", "Aligns the poses to the depth.",
     ["--icp"], []),
)
#: The options ticked by default: none.
DEFAULT_ON = ()
#: The options ticked for the bundled examples' recordings: selecting a recorded example
#: ticks them, so "Play recorded runs" is available. Test-time refinement: the examples
#: show the best result; an upload runs the faster default.
RECORDED_OPTIONS = ("Test-time refinement",)
#: The options and menus shown under "Advanced".
ADVANCED_OPTIONS = ("ICP pose refinement", "Depth + cameras")


def options(mode) -> tuple:
    """``OPTIONS`` offered in ``mode``: the same in every mode."""
    return OPTIONS


#: The depth + camera backend menu (``run_demo.py --depth``): LoopMap the default, and
#: map-anything for a clip (``run_demo.DEFAULT_DEPTH``).
DEPTH_INFO = "The model that predicts the views' depth and cameras."
DEPTH_CHOICE = ("Depth + cameras", DEPTH_INFO,
                {"LoopMap": [], "map-anything": ["--depth", "map_anything"]})
CLIP_DEPTH_CHOICE = ("Depth + cameras", DEPTH_INFO,
                     {"map-anything": [], "LoopMap": ["--depth", "loopmap"]})


def choices(mode) -> list:
    """Run choices shown as menus in ``mode``: (label, info, {choice: arguments added to
    ``run_demo.py``}), the first choice the default: the depth backend, and in
    ``dynamic``: the appearance, and where the shapes come from."""
    if mode != "dynamic":
        return [DEPTH_CHOICE]
    return [CLIP_DEPTH_CHOICE,
            ("Appearance", "One for the whole clip, or each frame's own.",
             {"Canonical": [], "Per frame": ["--per-frame-appearance"]}),
            ("Shapes", "One deforming mesh (ActionMesh), or an independent shape per frame.",
             {"ActionMesh": [], "SAM 3D per frame": ["--per-frame-shapes"]})]


#: Added to every run. Of the blocks' own outputs (off: ``run_demo.py``'s minimal outputs)
#: only the 3D view's previews are written (voxel grids, object splats); the rest (renders,
#: debug plots, metrics) took ~40% of a multi-view run's time. FINAL writes only what the
#: app shows (the world splats + background, ``poses.json``), one flag per output it
#: leaves out: 17.5 s to ~2 s for a single object.
RUN_ARGS = ["output.save_previews=true",
            # FINAL's outputs the app does not show
            "output.save_metrics=false", "output.save_final_state=false",
            "output.save_output_ply=false", "output.save_output_mesh=false",
            "output.save_renders=false", "output.save_output_renders=false",
            "output.save_synth_nvs=false", "output.save_final_colmap=false",
            "output.save_timing_plot=false", "output.save_viz_orbit=false",
            "output.save_viz_world_space=false", "output.save_viz_track_overlays=false",
            # a clip's background from its first and last frames (each sees the same backdrop)
            "output.world_background_timestamps=2"]

#: The worker's environment: GenIA then reports its loops' progress as ``@@progress`` lines
#: (``genia.core.utils.progress``), which the app shows as bars, and streams each object's
#: current placement to ``live_poses.json`` (``genia.core.utils.live_poses``), which moves the
#: previews in the 3D view. The allocator setting is ``run_demo.py --low-vram``'s: an
#: environment variable, read once per process, so the worker always has it.
ENV = {"GENIA_PROGRESS": "1", "GENIA_LIVE_POSES": "1",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

#: Where the bundled examples' recordings are published: the ``replays/`` folder of the demo's
#: Hugging Face Space (``space/build_zerogpu.py --replays`` puts them there), fetched when an
#: example is first played (``GENIA_REPLAYS_URL`` overrides it; empty: none).
REPLAYS_URL = os.environ.get(
    "GENIA_REPLAYS_URL",
    "https://huggingface.co/spaces/facebook/GenIA/resolve/main/replays").rstrip("/")

#: What the app's worker runs per click, as ``python <ENTRY> <overrides>``.
ENTRY = "-m genia.core"

#: Below this much free GPU memory, the app's Auto low-VRAM mode is on (``run_demo.py``'s rule).
LOW_VRAM_BELOW_GIB = run_demo.LOW_VRAM_BELOW_GIB


#: Most points of the input depth cloud the 3D view loads: per frame of a clip, and per
#: scene otherwise (the recordings, kept under the Space's 1 GB, are thinned the same way).
CLIP_FRAME_POINTS, SCENE_POINTS = 10_000, 100_000


def run_overrides(mode, data_root, scene, low_vram: bool, args):
    """``(overrides, stage)`` for one run: ``ENTRY``'s overrides, ``run_demo.py``'s for the
    same command line, and no staging command: a clip's ActionMesh fit, when it has none
    yet, is part of the run (``gt_shapes_inversion.fit_missing``, after PREPROCESSING), so
    the app shows the clip's depth and cameras first and asks ZeroGPU once."""
    flag = "--low-vram" if low_vram else "--no-low-vram"
    overrides, _env = run_demo.plan(
        [mode, "--data-root", str(data_root), "--scene", scene, flag, *args])
    points = CLIP_FRAME_POINTS if mode == "dynamic" else SCENE_POINTS
    overrides = [*overrides, f"output.preprocessing_colmap_max_points={points}"]
    return overrides, None   # _env is in ENV


def worker_overrides(roomy: bool) -> list[str]:
    """Added to every run of the warm worker. On a GPU with room to spare (``roomy``),
    the depth model stays loaded between runs too; otherwise it waits in CPU memory
    between them (moved back in ~1 s, where loading it takes ~15 s)."""
    return ["processing.keep_recon_model=true" if roomy else "processing.park_recon_model=true"]


def warmup(overrides) -> None:
    """Load, in the worker before any click, what a run with ``overrides`` would load
    first: SAM 3D's backbone, and LoopMap, the default depth model (on the GPU when it is
    kept loaded, else parked in CPU memory)."""
    import genia.core.run  # noqa: F401 — the pipeline's imports, and its sys.path setup
    import torch

    from genia.core.backbone import config_path, sam3d_inference

    torch.zeros(1, device="cuda")   # CUDA's own start-up
    print("Initializing inference pipeline (warm-up)", flush=True)
    sam3d_inference(config_path(), compile=False)
    from genia.core.utils.model_cache import ModelCache

    ModelCache.get().loopmap_model   # prints "Loading LoopMap model:"
    if "processing.park_recon_model=true" in overrides:
        ModelCache.get().release_reconstruction_models(park=True)
    print("Warm: ready to reconstruct.", flush=True)

def run_in_process(overrides, stop_file) -> int:
    """One run in this process, as ``python <ENTRY> <overrides>`` would do it, for the app's
    in-process runner (``genia_demo/ui/inprocess.py``: ZeroGPU). Returns the exit status: 0, or
    ``-SIGTERM`` when ``stop_file`` appeared (the host's Stop; ``progress.watch_stop_file``);
    a failure raises."""
    import signal

    from hydra import compose, initialize_config_module

    from genia.core.run import run
    from genia.core.utils import progress

    with initialize_config_module("genia.core.configs", version_base=None):
        cfg = compose("genia", overrides=list(overrides))
    progress.watch_stop_file(stop_file)
    try:
        run(cfg)
    except progress.Stopped:
        return -signal.SIGTERM
    return 0


#: GPU seconds a run asks ZeroGPU for, by mode: ``(fixed, per object)``. Measured on the
#: bundled scenes (RTX 4090, low-VRAM mode) at up to ~210 s (image, 2 objects), ~350 s
#: (multi-view, 3) and ~240 s (a 16-frame clip, 1; ActionMesh's fit aside: ``FIT_GPU_SECONDS``)
#: with a 40-iteration FINETUNE, and ~1.6x that at the 100 it runs now. Most of a run is per
#: object (each object's shape, appearance and pose take their turn), so a scene of many
#: objects asks for more: a flat request let a many-object upload outrun it, and ZeroGPU
#: aborted the run. Without test-time refinement a run asks for half.
GPU_SECONDS = {"image": (120, 90), "multiview": (300, 100), "dynamic": (240, 240)}


def _scene(overrides) -> Path:
    """The run's scene folder."""
    opts = dict(o.split("=", 1) for o in overrides if "=" in o)
    return Path(opts.get("dataset.path", "")) / opts.get("dataset.scene_name", "")


def _objects(scene: Path) -> int:
    """How many objects ``scene`` has (its classes file), 1 if it cannot tell."""
    found = [*scene.glob("*_classes.json"), *scene.glob("segmentations/classes.json")]
    try:
        return max(1, len(json.loads(found[0].read_text()))) if found else 1
    except (OSError, ValueError):
        return 1


def _mode(overrides) -> str:
    return ("image" if "dataset=image" in overrides else
            "dynamic" if "dataset=dyncustom" in overrides else "multiview")


#: GPU seconds a run that fits a clip's ActionMesh meshes first asks ZeroGPU for on top, per
#: object (~165 s each for a 16-frame clip, RTX 4090: ``demo/data/dynamic/camel/actionmesh/
#: timing.json``).
FIT_GPU_SECONDS = 300


def _fits(overrides) -> bool:
    """Whether the run fits its clip's ActionMesh meshes first (none there yet)."""
    return ("gt_shapes_inversion.fit_missing=true" in overrides
            and not run_demo.actionmesh_fitted(_scene(overrides) / "actionmesh"))


#: How long a run takes, by mode: ``(fixed, per object, test-time refinement per object and
#: view)`` seconds, fitted to the bundled examples' recordings (RTX 4090;
#: test-time refinement is most of a still scene's run: 86 s of lab_turtle's 111, 270 of
#: pablo's 410, its 3 objects in 2 views). ActionMesh's fit of an uploaded clip adds
#: ``FIT_SECONDS`` per object (its 16 frames).
RUN_SECONDS = {"image": (25, 15, 90), "multiview": (30, 30, 45), "dynamic": (20, 130, 35)}
FIT_SECONDS = 170


def run_estimate(overrides, stage=None) -> tuple[int, str]:
    """``(seconds, why)``: how long a run with ``overrides`` takes (ActionMesh's fit of its
    clip included, when it has none yet), and what makes it that long, in words. ``stage``:
    the app's staging command, None here (``run_overrides``)."""
    mode, scene = _mode(overrides), _scene(overrides)
    objects = _objects(scene)
    views = len(list((scene / "rgbs").glob("*"))) if mode == "multiview" else 1
    fixed, per_object, refine = RUN_SECONDS[mode]
    seconds = fixed + per_object * objects
    why = [f"{objects} object{'s' if objects > 1 else ''}"]
    if mode == "multiview":
        why[0] += f" in {views} views"
    if "finetuning=none" not in overrides:
        seconds += refine * objects * views
        why.append("test-time refinement")
    if _fits(overrides):
        seconds += FIT_SECONDS * objects
        why.append("the clip's motion fitted first")
    return round(seconds), ", ".join(why)


def gpu_seconds(overrides) -> int:
    """The GPU time to request for a run with ``overrides``: ActionMesh's fit of its clip on
    top, when it has none yet (``_fits``)."""
    fixed, per_object = GPU_SECONDS[_mode(overrides)]
    objects = _objects(_scene(overrides))
    seconds = fixed + per_object * objects
    if "finetuning=none" in overrides:
        seconds //= 2
    else:
        seconds = int(seconds * 1.6)
    return seconds + (FIT_GPU_SECONDS * objects if _fits(overrides) else 0)


#: ``(block, config section)`` in run order, for the step table: a block is a step when its
#: section is ``enabled`` in the run's ``config.yaml``.
STEPS = BLOCKS
#: What the status line calls each step, and the work before the first one
#: (``step_labels.yaml``, beside this file, to edit by hand).
_LABELS = yaml.safe_load(Path(__file__).with_name("step_labels.yaml").read_text())
#: ``{block: label}``.
STEP_LABELS = _LABELS["steps"]
#: The loops a step's status line names while they run (``step_labels.yaml``).
SHOWN_TASKS = tuple(_LABELS.get("shown_tasks", ()))
#: ``(log marker, label)``: the status from when the run prints the marker, before its first
#: block (the last one seen wins); the empty marker, first, is in every log: the start.
PHASES = (("", _LABELS["start"]),
          *((p["marker"], p["label"]) for p in _LABELS["phases"]))
