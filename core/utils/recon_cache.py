# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Per-scene disk cache for the reconstruction backends (map-anything, LoopMap).

A reconstruction model's output is a pure function of its inputs -- the images, the
three optional conditioning signals, and which checkpoint is loaded. It does NOT depend
on the pipeline recipe, which is what makes caching it safe where caching a pipeline
BLOCK is not: ``output.save_cache=false`` / ``processing.resume_from_cache=false`` exist
so a stale block hit cannot skip work the config asked for, and a content-keyed
depth cache cannot go stale that way.

Useful for demos, where the same example scene is re-run repeatedly. The **model id is
part of the key**, so a result from one checkpoint is never served to another.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

CACHE_VERSION = 2          # bump to invalidate every cache on a format change
# 2 (2026-11-17): K is corner-convention (map-anything's predicted K +0.5 px,
#   `index_grid_to_corner_K`).


def index_grid_to_corner_K(K, sign: float = 1.0) -> np.ndarray:
    """A K defined on the INTEGER pixel grid (the ray through index ``u`` is
    ``(u - cx) / fx``, as map-anything builds and recovers it) in the corner convention,
    where that ray belongs to the pixel's centre ``u + 0.5``: ``cx``, ``cy`` + 0.5.
    ``sign=-1`` is the inverse, for a K handed TO such a model. Same rays, same depth."""
    K = np.array(K, copy=True)
    K[..., 0, 2] += 0.5 * sign
    K[..., 1, 2] += 0.5 * sign
    return K


@dataclass
class ReconResult:
    """Per-frame output from a reconstruction backend (map-anything)."""

    depth_map_z: np.ndarray
    """Z-depth map, shape (H, W), float32."""

    K_matrix: np.ndarray
    """Camera intrinsics, shape (3, 3), float32."""

    valid_mask: np.ndarray
    """Boolean validity mask, shape (H, W)."""

    c2w: np.ndarray
    """Camera-to-world transform, shape (4, 4), float32."""

    cropped_image: Optional[np.ndarray] = None
    """RGB image cropped/resized to match the depth map, shape (H, W, 3), uint8.
    Set when the model predicted depth (not dataset depth).  The caller should use this
    instead of the original image so that RGB and depth are pixel-aligned."""


def cache_key(images, frame_indices, dataset_depths, dataset_intrinsics,
              dataset_camera_poses, model_id: str) -> str:
    """SHA-256 over every input the model sees, plus the loaded checkpoint id."""
    h = hashlib.sha256()
    h.update(f"v{CACHE_VERSION}|{model_id}".encode())
    h.update(repr(list(frame_indices)).encode())
    for img in images:
        h.update(f"|{img.shape}{img.dtype}".encode())
        h.update(img.tobytes())          # tobytes() is C-order regardless of layout
    # Named, so a value moving between conditioning slots changes the key.
    for name, table in (("depths", dataset_depths),
                        ("intrinsics", dataset_intrinsics),
                        ("poses", dataset_camera_poses)):
        h.update(f"|{name}:".encode())
        if not table:
            continue
        for idx in sorted(table):
            arr = np.asarray(table[idx], dtype=np.float32)
            h.update(f"|{idx}{arr.shape}".encode())
            # NaN marks invalid GT-depth pixels and never equals itself, so it is
            # replaced by a sentinel rather than hashed raw.
            h.update(np.nan_to_num(arr, nan=-12345.0).tobytes())
    return h.hexdigest()


def masking_key_suffix(mask_edges: bool, confidence_min: Optional[float]) -> str:
    """The output-filtering options as a key fragment, EMPTY when they are at defaults.

    map-anything filters its own output (`recon_mask_edges`, `recon_confidence_min`)
    and must key on it: a filtered result must not be served to an unfiltered request.
    The empty-when-default rule keeps a default-filtered entry's key independent of
    which off-by-default filtering options exist.
    """
    if mask_edges and confidence_min is None:
        return ""
    return f"|edges={mask_edges}|confmin={confidence_min}"



def resolve_confidence_min(processing, backend: Optional[str]) -> Optional[float]:
    """The ``conf`` threshold this run filters ``backend``'s depth with, or None.

    ``processing.recon_confidence_min`` holds one threshold PER BACKEND, in that
    backend's own units (map-anything's ``conf`` is ``expp1``, floor 1.0 = guessing),
    null where none is calibrated.
    ``processing.recon_confidence_filter`` turns the filter on. On, a backend with no
    calibrated value is still not filtered, with a note: one value does not carry over
    to another backend (1.01, map-anything's, takes Depth Anything 3's background from
    97.8% to 28.2% of its pixels).
    """
    table = getattr(processing, "recon_confidence_min", None)
    if table is not None and not hasattr(table, "get"):
        raise ValueError(
            f"processing.recon_confidence_min is one threshold per backend since "
            f"2026-12-03 ({{backend: value}}), and the filter has its own switch: "
            f"processing.recon_confidence_filter=true uses the calibrated value of the "
            f"backend in use; processing.recon_confidence_min.<backend>=<value> sets one. "
            f"Got the single value {table!r}.")
    if not getattr(processing, "recon_confidence_filter", False):
        return None
    value = (table or {}).get(backend) if backend is not None else None
    # The note only where a threshold could be set: a backend with no conf (MoGe) has no slot.
    if value is None and table is not None and backend in table:
        print(f"[depth] recon_confidence_filter is on, but no confidence threshold is "
              f"calibrated for {backend}: its depth is not filtered "
              f"(processing.recon_confidence_min.{backend} sets one).")
    return value

_FIELDS = ("depth_map_z", "K_matrix", "valid_mask", "c2w", "cropped_image")


def _flatten(results: Dict[int, ReconResult]) -> Dict[str, np.ndarray]:
    """`{idx: ReconResult}` as one flat npz payload."""
    flat: Dict[str, np.ndarray] = {"__frames__": np.array(sorted(results), dtype=np.int64)}
    for idx, res in results.items():
        for name in _FIELDS:
            arr = getattr(res, name)
            if arr is not None:   # cropped_image is None when depth came from the dataset
                flat[f"{idx}|{name}"] = arr
    return flat


def _load_results(path, label: str) -> Optional[Dict[int, ReconResult]]:
    """The cached results, or None on a miss -- a corrupt or partial file is a miss
    too (recomputed and overwritten), never an exception mid-run."""
    from .timing import get_timer

    if not path.is_file():
        return None
    with get_timer().exclude():
        try:
            with np.load(path) as data:
                out = {}
                for idx in data["__frames__"].tolist():
                    fields = {name: data[f"{idx}|{name}"] for name in _FIELDS
                              if f"{idx}|{name}" in data}
                    out[int(idx)] = ReconResult(**fields)
            print(f"  {label}: loaded cached depth from {path}")
            return out
        except Exception as exc:   # noqa: BLE001 — any load failure is just a miss
            print(f"  {label}: ignoring unreadable cache ({exc}): {path}")
            return None


def run_cached(
    run_fn: Callable[[List[np.ndarray], List[int]], Dict[int, ReconResult]],
    images: List[np.ndarray],
    frame_indices: List[int],
    dataset_depths: Optional[Dict[int, np.ndarray]] = None,
    dataset_intrinsics: Optional[Dict[int, np.ndarray]] = None,
    dataset_camera_poses: Optional[Dict[int, np.ndarray]] = None,
    cache_dir: Optional[str] = None,
    *,
    model_id: str,
    label: str,
    tag: str,
) -> Dict[int, ReconResult]:
    """``run_fn``, reusing a previous result for identical inputs.

    ``cache_dir=None`` (the default) delegates straight through, so this is a no-op
    unless a caller opts in.

    ``run_fn`` is called as ``run_fn(images, frame_indices)``; a backend that consumes
    conditioning binds it beforehand (``functools.partial``). The three conditioning
    tables reach this function for the KEY alone, so a backend that ignores them does
    not have to declare them.

    The key hashes the images' bytes, the conditioning arrays and the model id --
    everything the model sees. Hashing content rather than paths/mtimes costs
    milliseconds against a multi-second forward pass and cannot be fooled by a scene
    dir rewritten in place.
    """
    from pathlib import Path

    from . import disk_cache
    from .timing import get_timer, measure_core_seconds

    if not cache_dir:
        return run_fn(images, frame_indices)

    key = cache_key(images, frame_indices, dataset_depths, dataset_intrinsics,
                    dataset_camera_poses, model_id)
    path = Path(cache_dir) / f"{key}.npz"
    cached = _load_results(path, label)
    if cached is not None:
        # Charge the hit what the miss cost, so a cached run's PREPROCESSING seconds
        # stay comparable with a cold one's instead of reporting ~0s for the depth pass.
        disk_cache.credit_cached_work(path, log_prefix=f"  [{tag}-cache]")
        return cached

    with measure_core_seconds() as span:
        results = run_fn(images, frame_indices)
    try:
        with get_timer().exclude():
            flat = _flatten(results)
        # Compressed: depth float32 and the bool mask pack several times smaller, for a
        # small cost on a write that only follows a (much slower) miss. `np.load` reads
        # compressed and uncompressed entries alike.
        disk_cache.atomic_write(
            path, lambda tmp: np.savez_compressed(tmp, **flat), tmp_suffix=".npz",
            meta={disk_cache.GENERATION_SECONDS: span.seconds,
                  "frames": len(frame_indices)},
            log=f"  {label}: cached depth",
        )
    except OSError as exc:
        # A read-only scene dir (a shipped example on a share) must cost the cache,
        # not the run -- we already have the results.
        print(f"  {label}: could not write cache ({exc})")
    return results


__all__ = ["ReconResult", "CACHE_VERSION", "cache_key", "edge_mask", "index_grid_to_corner_K",
           "run_cached"]


#: Datasets whose true intrinsics ``Sequence`` feeds map-anything as conditioning.
GT_K_DATASETS = ("gso", "co3d", "oursactionbench", "mvsynth")


#: map-anything's edge-test thresholds (its ``infer``), for :func:`edge_mask`.
_EDGE_NORMAL_TOL_DEG, _EDGE_DEPTH_RTOL = 5.0, 0.03


def edge_mask(depth_z: np.ndarray, K: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pixels to KEEP under map-anything's edge test, for a backend that has none of its
    own (LoopMap), so ``recon_mask_edges`` means one thing across backends.

    It imports the three primitives map-anything's ``infer`` calls and composes them the
    same way at the same thresholds. ``mapanything.utils.geometry`` leaves
    ``torch.backends.cuda.matmul.allow_tf32`` alone (the leak is in
    ``mapanything.utils.image``); do not broaden the import. Normals are in camera space:
    the test compares neighbouring normals, which a rigid transform leaves unchanged.
    """
    from .model_cache import submodule_on_path

    submodule_on_path("map-anything")
    from mapanything.utils.geometry import depth_edge, normals_edge, points_to_normals

    from .depth import pinhole_xy

    if not valid.any():
        return valid
    v, u = np.mgrid[:depth_z.shape[0], :depth_z.shape[1]]
    points = np.stack((*pinhole_xy(u, v, depth_z, K), depth_z), axis=-1)
    normals, normals_mask = points_to_normals(points, mask=valid)
    return ~(depth_edge(depth_z, rtol=_EDGE_DEPTH_RTOL, mask=valid)
             & normals_edge(normals, tol=_EDGE_NORMAL_TOL_DEG, mask=normals_mask))

