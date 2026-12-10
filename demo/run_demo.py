#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Run GenIA on the bundled demo inputs.

    python demo/run_demo.py image                    # single image (default scene: lab_duo)
    python demo/run_demo.py image --scene lab_turtle
    python demo/run_demo.py image --icp              # ICP pose refinement instead of photometric
    python demo/run_demo.py multiview                # 2 views of one static scene (pablo)
    python demo/run_demo.py dynamic                  # 16-frame clip, static camera (dinosaur)
    python demo/run_demo.py dynamic --per-frame-shapes   # SAM3D's per-frame shapes, no ActionMesh
    python demo/run_demo.py dynamic --per-frame-appearance   # ActionMesh shapes, appearance per frame
    python demo/run_demo.py image output.save_viz_orbit=false   # extra Hydra overrides pass through
    python demo/run_demo.py image --dry-run          # print the command instead of running it
    python demo/run_demo.py image --no-minimal-outputs   # also write every block's renders and metrics
    python demo/run_demo.py image --data-root DIR --scene NAME   # your own scene: DIR/image/NAME/
    python demo/run_demo.py image --low-vram         # fit a 24 GB GPU (default: auto)

Each setting is one ``python -m genia.core`` call. None of the inputs carry depth or
cameras, so a model predicts both: LoopMap, map-anything for a clip (``--depth``). Results are
written to ``results/{experiment}/{dataset}/{scene}/{timestamp}/`` in the checkout
(``GENIA_RESULTS`` overrides it). Every run starts from scratch: the pipeline cache, the
Stage-1 shape cache and the depth cache are off (re-enable one by passing
its override, e.g. ``processing.resume_from_cache=true``). Only ``final/`` and
``preprocessing/``'s COLMAP export are written by default: the per-block renders, videos and
metrics are skipped (``--no-minimal-outputs`` keeps them).

Dynamic scenes take their shapes from ActionMesh: per-frame meshes of one deforming
object, fitted into ``{scene}/actionmesh/`` on first use by the GenIA run itself
(``gt_shapes_inversion.fit_missing``: ``core/actionmesh_video.py`` in the same process,
in GT_SHAPES_INVERSION, after PREPROCESSING), are injected in place of SAM3D's shape
prediction.
``--per-frame-shapes`` uses SAM3D's
independent per-frame shapes instead (no canonical object, so no tracks or interpolation).

``--low-vram`` gradient-checkpoints FINETUNE's decoder on every object, not only the large
ones, at about twice FINETUNE's time: the image and multi-view demos then peak at ~16 GB
instead of running out of memory on a 24 GB GPU. By default it is on when the GPU has
less than ``LOW_VRAM_BELOW_GIB`` free.
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys

GENIA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(GENIA, "demo", "data")

# No caching: no resume from (or writing of) the pipeline cache, no Stage-1 shape cache.
# The depth cache is off by default (processing.cache_reconstruction).
NO_CACHE = [
    "processing.resume_from_cache=false",
    "output.save_cache=false",
]
# Only where shape_init runs: its group carries the key.
NO_SHAPE_CACHE = ["shape_init.shape_cache_dir=null"]

# No final pose refinement (global_pose_refine_2, after FINETUNE): FINETUNE already refines
# each object's pose with its appearance, and the demo skips the extra pass.
NO_FINAL_POSE_REFINE = ["global_pose_refine@global_pose_refine_2=none"]

# Skip the per-block renders, videos and metrics; FINAL still writes all of final/.
MINIMAL_OUTPUTS = [
    "output.suppress_intermediate_renders=true",
    "output.suppress_intermediate_metrics=true",
]

# Checkpoint FINETUNE's decoder whatever the object's size (the default only does from
# 30k voxels, sized for 40 GB), and let the allocator grow segments instead of fragmenting.
# `++` (add or override): `finetuning=none` has no such key, and must still compose.
LOW_VRAM = ["++finetuning.decoder_checkpoint_min_voxels=0"]
LOW_VRAM_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
#: ``--low-vram`` defaults on below this much FREE GPU memory: an idle 24, 32 or 40 GB card,
#: or a larger one that other processes already use.
LOW_VRAM_BELOW_GIB = 44

SETTINGS = {
    # One RGB image + instance mask: {scene}/0000.png + 0000_mask.png.
    "image": {
        "default_scene": "lab_duo",
        "overrides": [
            "+experiment=mono_static",
            "dataset=image",
            "pipeline=mono_ours",
        ],
        "static": True,
    },
    # Several stills of one static scene: {scene}/rgbs/NNNNN.png + segmentations/NNNNN.png.
    "multiview": {
        "default_scene": "pablo",
        "overrides": [
            "+experiment=mv_static",
            "dataset=mvcustom",
            "pipeline=mv_ours",
        ],
        "static": True,
    },
    # A monocular clip, one frame per timestep: {scene}/rgbs/ + segmentations/, plus an
    # optional poses.json with the camera per frame (all identity here: a static camera).
    # The shape source (SHAPE_INJECTION or PER_FRAME_SHAPES below) is added on top.
    "dynamic": {
        "default_scene": "dinosaur",
        "overrides": [
            "+experiment=mono_dyn",
            "dataset=dyncustom",
            "pipeline=mono_ours",
        ],
        "static": False,
    },
}

# Static scenes (image, multiview) by default run a per-frame appearance pass before the
# first pose refinement and make that refinement render-based: it renders those per-frame
# Gaussians, so the two go together. Its RGB terms are down-weighted to a tenth
# (global_pose_refine/low_rgb.yaml), so depth and chamfer lead. A clip (dynamic) skips the
# refinement by default. --icp keeps the pipeline default instead: no early appearance pass
# and an ICP refinement against the shape, in every setting.
PHOTOMETRIC_REFINE = [
    "appearance_init=perframe",
    "global_pose_refine@global_pose_refine_1=low_rgb",
]
NO_REFINE = ["global_pose_refine@global_pose_refine_1=none"]


# Dynamic shape source (default): ActionMesh meshes staged at
# {scene}/actionmesh/obj_NNN/mesh_NN.glb instead of SAM3D's shape prediction, one deforming
# shape per object. Its appearance (CANONICAL_APPEARANCE or, with --per-frame-appearance,
# PER_FRAME_APPEARANCE) is added on top.
SHAPE_INJECTION = [
    "gt_shapes_inversion=actionmesh",
    "gt_shapes_inversion.scene_subdir=actionmesh",
    "gt_shapes_inversion.fit_missing=true",   # the run fits them first when missing
    "shape_and_poses_init@shape_init=none",
]

# Appearance fused onto the canonical object, FINETUNE's canonical strategy (the default).
CANONICAL_APPEARANCE = ["appearance_init@appearance_init_2=canonical_unified"]
# Appearance per frame, each frame's FINETUNE on its own (no fusion across frames).
PER_FRAME_APPEARANCE = [
    "appearance_init@appearance_init_2=perframe_guided",
    "finetuning=perframe",
]

# Dynamic shape source with --per-frame-shapes: SAM3D predicts every frame's shape
# independently, so appearance stays per frame. FINETUNE refines each frame's pose.
PER_FRAME_SHAPES = [
    *PER_FRAME_APPEARANCE,
    *NO_SHAPE_CACHE,
]

#: ActionMesh's frame budget per clip.
ACTIONMESH_FRAMES = (16, 31)


def scenes(setting, data_root=DATA):
    root = os.path.join(data_root, setting)
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def default_low_vram():
    """Whether ``--low-vram`` is on when not given: under ``LOW_VRAM_BELOW_GIB`` free on the GPU.

    Asked in a child process: a CUDA query in this one would keep a CUDA context (~400 MB)
    on the GPU for the whole run.
    """
    query = "import torch; print(torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else -1)"
    out = subprocess.run([sys.executable, "-c", query], capture_output=True, text=True)
    free = int(out.stdout.split()[-1]) if out.returncode == 0 else -1
    return 0 <= free < LOW_VRAM_BELOW_GIB * 2**30


#: Depth + camera backends a run can take (``--depth``): ``processing=<name>``.
DEPTH_BACKENDS = ("loopmap", "map_anything")
#: Each setting's default backend: map-anything for a clip, LoopMap otherwise.
DEFAULT_DEPTH = {"image": "loopmap", "multiview": "loopmap", "dynamic": "map_anything"}


def build_overrides(setting, scene=None, icp=False, extra=(), per_frame_shapes=False,
                    minimal_outputs=True, data_root=DATA, low_vram=False,
                    per_frame_appearance=False, depth=None):
    """The Hydra overrides of one demo run, on ``data_root/<setting>/<scene>/``."""
    depth = depth or DEFAULT_DEPTH[setting]
    if depth not in DEPTH_BACKENDS:
        raise ValueError(f"unknown depth backend {depth!r}; one of {DEPTH_BACKENDS}")
    spec = SETTINGS[setting]
    scene = scene or spec["default_scene"]
    root = os.path.join(os.path.abspath(data_root), setting)
    if scene not in scenes(setting, data_root):
        raise ValueError(f"unknown {setting} scene {scene!r} in {root}; "
                         f"available: {scenes(setting, data_root)}")
    for flag, on in (("--per-frame-shapes", per_frame_shapes),
                     ("--per-frame-appearance", per_frame_appearance)):
        if on and setting != "dynamic":
            raise ValueError(f"{flag} applies to the dynamic setting, not {setting}")
    overrides = [
        *spec["overrides"],
        f"processing={depth}",
        *NO_CACHE,
        *NO_FINAL_POSE_REFINE,
        *(MINIMAL_OUTPUTS if minimal_outputs else []),
        f"dataset.path={root}",
        f"dataset.scene_name={scene}",
    ]
    suffix = []   # output.experiment_suffix, its parts
    if setting != "dynamic":
        overrides += NO_SHAPE_CACHE
    elif per_frame_shapes:
        overrides += PER_FRAME_SHAPES
        suffix.append("per_frame_shapes")
    else:
        overrides += SHAPE_INJECTION + [f"gt_shapes_inversion.gt_data_root={root}"]
        overrides += PER_FRAME_APPEARANCE if per_frame_appearance else CANONICAL_APPEARANCE
        suffix += ["per_frame_appearance"] if per_frame_appearance else []
    if icp:
        suffix.append("icp")
    else:
        overrides += PHOTOMETRIC_REFINE if spec["static"] else NO_REFINE
    if suffix:
        overrides.append(f"output.experiment_suffix={'_'.join(suffix)}")
    if low_vram:
        overrides += LOW_VRAM
    return overrides + list(extra)


def actionmesh_fitted(out_dir):
    """Whether ``out_dir`` holds a whole ActionMesh fit: meshes for every object its
    ``metadata.json`` lists (a fit cut off part-way has some only). The test of
    ``core/main.py::_actionmesh_fitted``, which this light script cannot import."""
    meta = os.path.join(out_dir, "metadata.json")
    if not os.path.isfile(meta):
        return False
    with open(meta) as f:
        objects = json.load(f)["objects"]
    return all(glob.glob(os.path.join(out_dir, o["dir"], "mesh_*.glb")) for o in objects)


def check_clip(scene, data_root=DATA):
    """Raise ValueError when ``scene``'s clip has no ActionMesh fit yet and ActionMesh cannot
    fit it (its length); the run fits it (``fit_missing``)."""
    scene_dir = os.path.join(os.path.abspath(data_root), "dynamic", scene)
    if actionmesh_fitted(os.path.join(scene_dir, "actionmesh")):
        return
    n_frames = len(glob.glob(os.path.join(scene_dir, "rgbs", "*")))
    lo, hi = ACTIONMESH_FRAMES
    if not lo <= n_frames <= hi:
        raise ValueError(
            f"ActionMesh fits clips of {lo}-{hi} frames; {scene} has {n_frames}. "
            f"Use --per-frame-shapes, or trim the clip.")


def _parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setting", choices=sorted(SETTINGS))
    parser.add_argument("--scene", help="scene under <data-root>/<setting>/ (default: per setting)")
    parser.add_argument("--data-root", default=DATA,
                        help="directory holding <setting>/<scene>/, laid out like demo/data "
                             "(default: demo/data)")
    parser.add_argument("--low-vram", action=argparse.BooleanOptionalAction, default=None,
                        help="checkpoint FINETUNE's decoder on every object, ~2x its time, to "
                             f"fit a 24 GB GPU (default: on below {LOW_VRAM_BELOW_GIB} GiB free)")
    parser.add_argument("--icp", action="store_true",
                        help="ICP pose refinement instead of the per-frame appearance + "
                             "photometric one (static settings) or none (dynamic)")
    parser.add_argument("--per-frame-shapes", action="store_true",
                        help="dynamic only: SAM3D's per-frame shapes instead of ActionMesh meshes "
                             "(appearance then per frame too)")
    parser.add_argument("--per-frame-appearance", action="store_true",
                        help="dynamic only: each frame's own appearance on ActionMesh's shapes, "
                             "instead of one fused onto the canonical object")
    parser.add_argument("--depth", choices=DEPTH_BACKENDS,
                        help="depth + camera backend (default: map_anything for dynamic, "
                             "loopmap otherwise); loopmap's "
                             "weights are gated: accept their licence on Hugging Face")
    parser.add_argument("--minimal-outputs", action=argparse.BooleanOptionalAction, default=True,
                        help="skip the per-block renders, videos and metrics; final/ is always "
                             "written (default: on)")
    parser.add_argument("--dry-run", action="store_true", help="print the command(s) and exit")
    return parser


def plan(argv=None):
    """One run of this script's command line ``argv``, without running it: ``(overrides,
    env)``, the ``python -m genia.core`` overrides and the environment they need. For a
    host that runs the pipeline itself, e.g. the demo app's warm worker. Raises ValueError
    on an unusable request."""
    args, extra = _parser().parse_known_args(argv)
    low_vram = default_low_vram() if args.low_vram is None else args.low_vram
    overrides = build_overrides(args.setting, args.scene, args.icp, extra,
                                args.per_frame_shapes, args.minimal_outputs,
                                args.data_root, low_vram, args.per_frame_appearance,
                                args.depth)
    if args.setting == "dynamic" and not args.per_frame_shapes:
        check_clip(args.scene or SETTINGS["dynamic"]["default_scene"], args.data_root)
    return overrides, (LOW_VRAM_ENV if low_vram else {})


def main():
    parser = _parser()
    args, _ = parser.parse_known_args()
    try:
        overrides, env = plan()
    except ValueError as exc:
        parser.error(str(exc))
    cmd = [sys.executable, "-m", "genia.core", *overrides]
    print(shlex.join([f"{k}={v}" for k, v in env.items()] + cmd), flush=True)
    if args.dry_run:
        return 0
    return subprocess.run(cmd, env={**os.environ, **env}).returncode


if __name__ == "__main__":
    sys.exit(main())
