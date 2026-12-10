#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Assemble the ZeroGPU Space's tree (a Gradio-SDK Space: pip only, no compiler, no GPU at
build time).

    python demo/space/build_zerogpu.py OUT --wheels DIR --replays REPLAYS

``OUT`` gets ``zerogpu/``'s ``app.py``, ``README.md`` (the Space's card) and ``packages.txt``
at its root; genia's tracked files in ``genia/``, its submodules' included as checked out
here (so with our patches applied, SAM 3D Objects' and ActionMesh's) but ``EXCLUDED`` (the
submodules' documentation media, which the code never reads and which would not fit the
Space's 1 GB),
and the 3D view's built bundle
(``submodules/3DView/demo/dist``, which is not tracked); the wheels in ``DIR`` (genia's CUDA
extensions, built for the Space's GPU: exactly ``WHEELS``; ``app.py`` installs them) in
``wheels/``; the recorded examples in ``REPLAYS``
(``demo/record_examples.py``'s, of the scenes still bundled in ``demo/data``) in
``replays/``, with their index (``genia_demo.ui.replay.write_index``), where the Space reads them and
other installs fetch them from (``method.REPLAYS_URL``); the model weights
``genia.core.download_weights`` fetches, as the card's ``preload_from_hub`` (Hugging Face
downloads the ungated ones as it builds the Space, so a start does not); and a
``requirements.txt``:
genia's own but ``NOT_IN_SPACE`` (``SPACE_BUILDS`` swapped in), the torch ``install.sh``
pins, and what ``install.sh`` installs from PyPI or git. What ``install.sh`` installs with ``--no-deps -e`` is
put on the import path by ``app.py`` instead. A ``.gitattributes`` sends every binary file
type in ``OUT`` to the Hub's large-file storage, which refuses binaries in plain git.
``OUT`` must not exist.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

GENIA = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(GENIA / "submodules" / "genia-demo"))
from genia_demo.ui.replay import write_index  # noqa: E402  (standard library only)

SPACE_FILES = ("app.py", "README.md", "packages.txt")
VIEWER_DIST = Path("submodules/3DView/demo/dist")
#: Tracked paths left out of the Space: the submodules' documentation media (images, videos,
#: example meshes), never read by code.
EXCLUDED = ("submodules/actionmesh/assets/", "submodules/actionmesh/third_party/TripoSG/assets/",
            "submodules/sam-3d-objects/notebook/images/",
            "submodules/sam-3d-objects/notebook/meshes/", "submodules/sam-3d-objects/doc/",
            "submodules/sam3/assets/", "submodules/sam3/examples/",
            "submodules/map-anything/assets/", "submodules/loopmap/assets/")
#: The CUDA extensions the Space installs as prebuilt wheels, by distribution name.
WHEELS = {"pytorch3d", "gsplat", "nvdiffrast", "fused_ssim", "diso"}
#: genia's requirements the Space leaves out: fpsample, ActionMesh's farthest-point sampling
#: on the CPU (on a GPU it takes pytorch3d's), which has no wheel for the Space's Python.
NOT_IN_SPACE = {"fpsample"}
#: genia's requirements the Space takes another build of: open3d's CUDA build starts CUDA as it
#: is imported (by SAM 3D Objects), outside torch, so ZeroGPU's GPU calls never start; GenIA
#: uses only open3d's CPU functions.
SPACE_BUILDS = {"open3d": "open3d-cpu"}

#: What install.sh installs besides genia's requirements.txt, for pip in one go. torch without
#: install.sh's ``+cu128`` (ZeroGPU accepts only a plain version): PyPI's 2.8.0 is that build.
REQUIREMENTS = """\
torch==2.8.0
torchvision==0.23.0
spaces
xformers==0.0.32.post2
spconv-cu126==2.3.8
cumm-cu126==0.7.11
uniception==0.1.6
moge @ git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8
utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183
"""


def preload_from_hub() -> str:
    """The card's ``preload_from_hub`` lines: the files ``download_weights`` fetches from the
    Hub, by repo, listed here from the Hub so the two cannot drift. Gated
    repos (SAM 3D Objects, SAM3, LoopMap) are left out: the Space's build fetches without a token, and
    they come at the start instead, with the Space's ``HF_TOKEN`` secret."""
    import fnmatch

    from huggingface_hub import HfApi

    sys.path.insert(0, str(GENIA.parent))
    from genia.core.download_weights import (
        ACTIONMESH_WEIGHTS, HF_PATTERNS, RUNTIME_HF, SAM3_WEIGHTS, SAM3D_REPO)

    wanted = [(SAM3D_REPO, ["checkpoints/*"]), *((r, HF_PATTERNS) for r in RUNTIME_HF),
              SAM3_WEIGHTS, *((r, ["*"]) for r, _ in ACTIONMESH_WEIGHTS)]
    lines = ["preload_from_hub:"]
    api = HfApi()
    for repo, patterns in wanted:
        if api.model_info(repo).gated:
            continue
        files = [f for f in api.list_repo_files(repo)
                 if any(fnmatch.fnmatch(f, pat) for pat in patterns)]
        lines.append(f"  - {repo} {','.join(files)}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--replays", type=Path, required=True,
                        help="recordings folder (demo/record_examples.py's <work-dir>/replays)")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists")
    wheels = sorted(args.wheels.glob("*.whl"))
    names = {whl.name.split("-")[0] for whl in wheels}
    if names != WHEELS:
        parser.error(f"wheels in {args.wheels}: {sorted(names)}; "
                     f"expected exactly {sorted(WHEELS)}")
    bundled = {(d.parent.name, d.name)
               for d in (GENIA / "demo" / "data").glob("*/*") if d.is_dir()}
    recorded = [d for d in args.replays.glob("*/*") if (d / "timeline.json").is_file()]
    if not recorded:
        parser.error(f"no recordings in {args.replays}")
    if not (GENIA / VIEWER_DIST / "webview.js").is_file():
        parser.error(f"build the 3D view first ({GENIA / VIEWER_DIST} has no webview.js)")
    listed = subprocess.run(["git", "ls-files", "-z", "--recurse-submodules"], cwd=GENIA,
                            capture_output=True, check=True).stdout.decode().split("\0")
    out = args.out / "genia"
    for rel in filter(None, listed):
        if rel.startswith(EXCLUDED):
            continue
        if (GENIA / rel).is_file():   # a tracked file deleted in the working tree is skipped
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(GENIA / rel, out / rel)
    shutil.copytree(GENIA / VIEWER_DIST, out / VIEWER_DIST, dirs_exist_ok=True)
    (args.out / "wheels").mkdir()
    for whl in wheels:
        shutil.copy2(whl, args.out / "wheels" / whl.name)
    for d in recorded:   # only the scenes still bundled: a removed one's recording stays out
        if (d.parent.name, d.name) in bundled:
            shutil.copytree(d, args.out / "replays" / d.parent.name / d.name)
    write_index(args.out / "replays")
    for name in SPACE_FILES:
        shutil.copy2(HERE / "zerogpu" / name, args.out / name)
    card = args.out / "README.md"   # the front matter's closing line gets the preload list first
    head, sep, body = card.read_text().partition("\n---\n")
    card.write_text(head + "\n" + preload_from_hub() + "---\n" + body)
    own = []
    for line in (GENIA / "requirements.txt").read_text().splitlines():
        name = line.split("=")[0].split("[")[0].strip()
        if line.strip() and not line.lstrip().startswith("#") and name not in NOT_IN_SPACE:
            own.append(line.replace(name, SPACE_BUILDS[name], 1) if name in SPACE_BUILDS
                       else line)
    (args.out / "requirements.txt").write_text(
        REQUIREMENTS + "\n".join(own) + "\n")
    binary = sorted({p.suffix for p in args.out.rglob("*.*")
                     if p.is_file() and b"\0" in p.read_bytes()[:8192]})
    (args.out / ".gitattributes").write_text(
        "".join(f"*{ext} filter=lfs diff=lfs merge=lfs -text\n" for ext in binary))
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
    shipped = sorted(f"{d.parent.name}/{d.name}" for d in (args.out / "replays").glob("*/*"))
    print(f"{args.out}: {size / 1e6:.0f} MB, {len(wheels)} wheels, recordings: {shipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
