# Copyright (c) Meta Platforms, Inc. and affiliates.

"""LoopMap multi-view depth and camera pose estimation (``processing=loopmap``).

A peer of map-anything: a joint multi-view model that predicts cameras as well as depth.
:func:`prediction_to_results` is pure numpy over the model's output;
:func:`run_loopmap` is the thin wrapper that produces one.

Conventions (read off LoopMap's own source, github.com/facebookresearch/loopmap):

* **Images only**: no GT depth, intrinsics or pose prior can be handed to it.
* **A looped VGGT-Omega**: the same weights are applied until the latent tokens settle
  (its latent-token RMSE rule) or ``max_steps`` passes (its default 32).
* ``camera_to_world`` is already camera-to-world in OpenCV axes (= R3), in the frame of
  view 0, so there is no inverse. ``depth`` is z-depth. ``intrinsics`` are FoV-built with
  a centred principal point ``(W/2, H/2)`` at the model's resolution (corner convention).
* **No confidence map**, so ``recon_confidence_min`` is rejected.
* **Patch 16, not 14.** The handed image (the shared model input, sides multiples of 14)
  is resized -- the same pixels, no further crop -- to the model's own rule (long side
  512, ``inference_size_hw``), and depth comes back to the handed size by NEAREST
  resampling, so no depth is blended across a silhouette.
* Its depth has **no metric scale**.

Weights: ``facebook/loopmap`` on the HF Hub (gated, FAIR Noncommercial Research License).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .recon_cache import (GT_K_DATASETS, ReconResult, edge_mask, masking_key_suffix,
                          run_cached)

LOOPMAP_HF_REPO = "facebook/loopmap"


def prediction_to_results(prediction, frame_indices: List[int], out_hw, *,
                          mask_edges: bool = True) -> Dict[int, ReconResult]:
    """LoopMap's output as ``{frame_idx: ReconResult}`` at ``out_hw``. Pure; no CUDA.

    ``prediction`` holds numpy arrays for one batch, at the model's resolution:
    ``camera_to_world`` (N, 4, 4), ``intrinsics`` (N, 3, 3) and ``depth`` (N, h, w).
    """
    import cv2

    H, W = out_hw
    h, w = np.asarray(prediction["depth"]).shape[1:3]
    to_out_K = np.diag([W / w, H / h, 1.0])

    results: Dict[int, ReconResult] = {}
    for i, frame_idx in enumerate(frame_indices):
        depth_z = cv2.resize(np.asarray(prediction["depth"][i], dtype=np.float32), (W, H),
                             interpolation=cv2.INTER_NEAREST_EXACT)   # centre-aligned, as K
        K = (to_out_K @ prediction["intrinsics"][i]).astype(np.float32)
        valid = np.isfinite(depth_z) & (depth_z > 0)
        if mask_edges:
            valid &= edge_mask(depth_z, K, valid)
        results[frame_idx] = ReconResult(
            depth_map_z=depth_z,
            K_matrix=K,
            valid_mask=valid,
            c2w=np.asarray(prediction["camera_to_world"][i], dtype=np.float32),
        )
    return results


def run_loopmap(
    mapper,
    images: List[np.ndarray],
    frame_indices: List[int],
    *,
    max_steps: int,
    dataset_type: str,
    mask_edges: bool = True,
) -> Dict[int, ReconResult]:
    """Run LoopMap jointly over ``images`` (uint8, one size) and return one
    :class:`ReconResult` per frame at that size. ``mapper`` is the loaded
    ``loopmap.LoopMapper`` (``ModelCache.loopmap_model``)."""
    import torch
    from loopmap.inference import inference_size_hw
    from PIL import Image

    assert len(images) == len(frame_indices)
    shapes = {img.shape[:2] for img in images}
    if len(shapes) != 1:
        raise ValueError(
            f"LoopMap needs every view at one resolution; got {sorted(shapes)}. "
            f"Sequence._crop_resize_to_model_input normally guarantees this.")
    if dataset_type in GT_K_DATASETS:
        print(f"  ! LoopMap: {dataset_type} has known GT intrinsics that this "
              f"images-only model cannot take -- its focal length is its own.")

    h, w = images[0].shape[:2]
    h_m, w_m = inference_size_hw(h, w)
    # PIL bicubic, as the model's own loader resizes.
    arr = np.stack([np.asarray(Image.fromarray(im).resize((w_m, h_m),
                                                          Image.Resampling.BICUBIC))
                    for im in images])
    batch = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
    looped = mapper.loop(batch, max_steps=max_steps)    # inference_mode + autocast inside
    out = looped.primary
    print(f"  LoopMap: {len(images)} view(s) at {w}x{h}, model input {w_m}x{h_m}, "
          f"{looped.stop_step}/{max_steps} passes"
          + ("" if looped.stopped else " (not settled)"))

    prediction = {key: getattr(out, key).cpu().numpy()
                  for key in ("camera_to_world", "intrinsics", "depth")}
    return prediction_to_results(prediction, frame_indices, (h, w), mask_edges=mask_edges)


def run_loopmap_cached(
    images: List[np.ndarray],
    frame_indices: List[int],
    cache_dir: Optional[str],
    dataset_type: str,
    mask_edges: bool = True,
    confidence_min: Optional[float] = None,
    *,
    load_model: Callable[[], Any],
    max_steps: int,
) -> Dict[int, ReconResult]:
    """:func:`run_loopmap`, reusing a previous result for identical inputs
    (:func:`recon_cache.run_cached`). ``max_steps`` joins the key.

    ``load_model()`` returns the ``LoopMapper`` and is called only on a miss.
    """
    if confidence_min is not None:
        raise ValueError("LoopMap predicts no confidence map, so recon_confidence_min "
                         "cannot be applied to it.")

    def runner(images, frame_indices):
        return run_loopmap(load_model(), images, frame_indices, max_steps=max_steps,
                           dataset_type=dataset_type, mask_edges=mask_edges)

    opts = masking_key_suffix(mask_edges, None)
    return run_cached(
        runner, images, frame_indices, cache_dir=cache_dir,
        model_id=f"{LOOPMAP_HF_REPO}/steps{max_steps}{opts}",
        label="LoopMap", tag="loopmap",
    )


__all__ = ["LOOPMAP_HF_REPO", "ReconResult", "prediction_to_results", "run_loopmap",
           "run_loopmap_cached"]
