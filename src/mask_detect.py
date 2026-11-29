"""Auto-detection and compositing helpers for bar censor masks."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DetectionParams:
  mode: str = "black"  # "black", "white", or "both"
  black_threshold: int = 50
  white_threshold: int = 220
  max_saturation: int = 35
  min_thickness: int = 3
  dilation: int = 2


@dataclass(frozen=True)
class ColorSeed:
  x: int
  y: int
  rgb: tuple[int, int, int]
  lab: tuple[float, float, float]


@dataclass(frozen=True)
class ColorDetectionParams:
  scope: str = "connected"  # "connected" or "rect"
  tolerance: float = 10.0  # CIELAB Delta-E threshold (0..100)
  edge_sensitivity: int = 45  # 0 disables; 1..100 stricter contour stopping
  fill_gaps: int = 2  # 0..8 px morphological closing for interior lineart gaps
  min_thickness: int = 3  # 0..12 px thin-line filter
  dilation: int = 2  # 0..10 px border dilation


# Precomputed sRGB (0..255) -> linear RGB lookup table for fast Lab conversion.
_SRGB_U8 = np.arange(256, dtype=np.float32) / 255.0
_SRGB_TO_LINEAR_LUT = np.where(
  _SRGB_U8 <= 0.04045,
  _SRGB_U8 / 12.92,
  np.power((_SRGB_U8 + 0.055) / 1.055, 2.4),
).astype(np.float32)

# sRGB linear -> XYZ (D65) already divided by D65 reference white (0.95047, 1.0, 1.08883).
_RGB_TO_XYZ_NORM_T = np.array(
  [
    [0.4124564 / 0.95047, 0.2126729, 0.0193339 / 1.08883],
    [0.3575761 / 0.95047, 0.7151522, 0.1191920 / 1.08883],
    [0.1804375 / 0.95047, 0.0721750, 0.9503041 / 1.08883],
  ],
  dtype=np.float32,
)
_LAB_EPSILON = np.float32(216.0 / 24389.0)
_LAB_KAPPA_SCALE = np.float32(903.3 / 116.0)
_LAB_OFFSET = np.float32(16.0 / 116.0)


def rgb_to_lab(rgb_array: np.ndarray) -> np.ndarray:
  """Convert an RGB uint8 array ``(H, W, 3)`` to float32 CIE L*a*b* (D65)."""
  if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
    raise ValueError(f"Expected (H, W, 3) RGB array, got shape {rgb_array.shape}.")
  if rgb_array.size == 0:
    return np.zeros(rgb_array.shape, dtype=np.float32)

  linear = _SRGB_TO_LINEAR_LUT[rgb_array]
  xyz = linear @ _RGB_TO_XYZ_NORM_T
  f_xyz = np.where(
    xyz > _LAB_EPSILON,
    np.cbrt(np.maximum(xyz, 0.0)),
    _LAB_KAPPA_SCALE * xyz + _LAB_OFFSET,
  )
  lab = np.empty_like(f_xyz, dtype=np.float32)
  lab[..., 0] = 116.0 * f_xyz[..., 1] - 16.0
  lab[..., 1] = 500.0 * (f_xyz[..., 0] - f_xyz[..., 1])
  lab[..., 2] = 200.0 * (f_xyz[..., 1] - f_xyz[..., 2])
  return lab


def sample_color_at(
  rgb_array: np.ndarray,
  x: int,
  y: int,
  *,
  lab_array: np.ndarray | None = None,
  neighbor_delta_e: float = 8.0,
) -> ColorSeed:
  """Sample a noise-robust color at ``(x, y)`` using center-anchored 3x3 averaging.

  Only neighbors within ``neighbor_delta_e`` of the clicked pixel are averaged so
  clicking near a thin bar's border never blends background color into the sample.
  """
  height, width = rgb_array.shape[:2]
  if height == 0 or width == 0:
    raise ValueError("Cannot sample color from an empty image.")
  cx = max(0, min(width - 1, int(x)))
  cy = max(0, min(height - 1, int(y)))

  x0 = max(0, cx - 1)
  x1 = min(width, cx + 2)
  y0 = max(0, cy - 1)
  y1 = min(height, cy + 2)

  rgb_patch = rgb_array[y0:y1, x0:x1]
  if lab_array is not None:
    lab_patch = lab_array[y0:y1, x0:x1]
  else:
    lab_patch = rgb_to_lab(rgb_patch)

  center_lab = lab_patch[cy - y0, cx - x0]
  diff = lab_patch - center_lab
  dist_sq = np.sum(diff * diff, axis=-1)
  similar = dist_sq <= (neighbor_delta_e * neighbor_delta_e)

  mean_lab = lab_patch[similar].mean(axis=0)
  mean_rgb = np.rint(rgb_patch[similar].astype(np.float32).mean(axis=0)).astype(
    np.int32
  )
  rgb_tuple = (
    int(np.clip(mean_rgb[0], 0, 255)),
    int(np.clip(mean_rgb[1], 0, 255)),
    int(np.clip(mean_rgb[2], 0, 255)),
  )
  lab_tuple = (float(mean_lab[0]), float(mean_lab[1]), float(mean_lab[2]))
  return ColorSeed(x=cx, y=cy, rgb=rgb_tuple, lab=lab_tuple)


def _erode_1d(mask: np.ndarray, size: int, axis: int) -> np.ndarray:
  """1D binary erosion with window length ``size`` along ``axis`` using edge padding."""
  if size <= 1 or mask.shape[axis] == 0:
    return mask.copy()
  before = (size - 1) // 2
  after = size - 1 - before
  pad = [(0, 0), (0, 0)]
  pad[axis] = (before, after)
  padded = np.pad(mask.astype(np.int32), pad, mode="edge")
  if axis == 0:
    csum = np.zeros((padded.shape[0] + 1, padded.shape[1]), dtype=np.int32)
    np.cumsum(padded, axis=0, out=csum[1:])
    window_sum = csum[size:] - csum[:-size]
  else:
    csum = np.zeros((padded.shape[0], padded.shape[1] + 1), dtype=np.int32)
    np.cumsum(padded, axis=1, out=csum[:, 1:])
    window_sum = csum[:, size:] - csum[:, :-size]
  return window_sum == size


def _dilate_1d(
  mask: np.ndarray, size: int, axis: int, *, reflected: bool = False
) -> np.ndarray:
  """1D binary dilation with window length ``size`` along ``axis``."""
  if size <= 1 or mask.shape[axis] == 0:
    return mask.copy()
  before = (size - 1) // 2
  after = size - 1 - before
  if reflected:
    before, after = after, before
  pad = [(0, 0), (0, 0)]
  pad[axis] = (before, after)
  padded = np.pad(mask.astype(np.int32), pad, mode="constant", constant_values=0)
  if axis == 0:
    csum = np.zeros((padded.shape[0] + 1, padded.shape[1]), dtype=np.int32)
    np.cumsum(padded, axis=0, out=csum[1:])
    window_sum = csum[size:] - csum[:-size]
  else:
    csum = np.zeros((padded.shape[0], padded.shape[1] + 1), dtype=np.int32)
    np.cumsum(padded, axis=1, out=csum[:, 1:])
    window_sum = csum[:, size:] - csum[:, :-size]
  return window_sum > 0


def morphological_open(mask: np.ndarray, min_thickness: int) -> np.ndarray:
  """Remove strokes thinner than ``min_thickness`` pixels via centered box opening."""
  if min_thickness <= 1 or not mask.any():
    return mask.copy()
  eroded = _erode_1d(_erode_1d(mask, min_thickness, axis=0), min_thickness, axis=1)
  if not eroded.any():
    return eroded
  return _dilate_1d(
    _dilate_1d(eroded, min_thickness, axis=0, reflected=True),
    min_thickness,
    axis=1,
    reflected=True,
  )


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
  """Expand a boolean mask by ``radius`` pixels using an octagonal structuring element."""
  if radius <= 0 or not mask.any():
    return mask.copy()
  result = mask.copy()
  height, width = result.shape
  for step in range(radius):
    grown = result.copy()
    if height > 1:
      grown[:-1, :] |= result[1:, :]
      grown[1:, :] |= result[:-1, :]
    if width > 1:
      grown[:, :-1] |= result[:, 1:]
      grown[:, 1:] |= result[:, :-1]
    # Alternate 8-connected and 4-connected steps for a rounded octagonal margin.
    if step % 2 == 0 and height > 1 and width > 1:
      grown[:-1, :-1] |= result[1:, 1:]
      grown[:-1, 1:] |= result[1:, :-1]
      grown[1:, :-1] |= result[:-1, 1:]
      grown[1:, 1:] |= result[:-1, :-1]
    result = grown
  return result


def morphological_close(mask: np.ndarray, radius: int) -> np.ndarray:
  """Close gaps and holes up to ``~2 * radius`` px wide without expanding outer borders."""
  if radius <= 0 or not mask.any():
    return mask.copy()
  pad = radius + 1
  padded = np.pad(mask, ((pad, pad), (pad, pad)), mode="edge")
  dilated = dilate_mask(padded, radius)
  closed = ~dilate_mask(~dilated, radius)
  return closed[pad:-pad, pad:-pad].copy()


def _edge_step_threshold(edge_sensitivity: int) -> float:
  """Map UI ``edge_sensitivity`` (1..100) to max neighbor Lab Delta-E step."""
  clamped = max(1, min(100, int(edge_sensitivity)))
  return 35.0 * (((101 - clamped) / 100.0) ** 1.8) + 1.5


def _min_lab_distance_sq(
  lab_patch: np.ndarray,
  seed_labs: Sequence[tuple[float, float, float]],
) -> np.ndarray:
  """Return per-pixel minimum squared Lab distance to any seed in ``seed_labs``."""
  min_dist_sq = np.full(lab_patch.shape[:2], np.inf, dtype=np.float32)
  for l_val, a_val, b_val in seed_labs:
    dl = lab_patch[..., 0] - np.float32(l_val)
    da = lab_patch[..., 1] - np.float32(a_val)
    db = lab_patch[..., 2] - np.float32(b_val)
    dist_sq = dl * dl + da * da + db * db
    np.minimum(min_dist_sq, dist_sq, out=min_dist_sq)
  return min_dist_sq


def _scanline_flood_fill(
  within_tol: np.ndarray,
  seed_coords: Sequence[tuple[int, int]],
  *,
  h_ok: np.ndarray | None = None,
  v_ok: np.ndarray | None = None,
) -> np.ndarray:
  """Fast 4-connected scanline flood fill with optional edge-barrier arrays."""
  height, width = within_tol.shape
  visited = np.zeros((height, width), dtype=bool)
  if height == 0 or width == 0 or not seed_coords:
    return visited

  queue: deque[tuple[int, int]] = deque()
  for sx, sy in seed_coords:
    if 0 <= sx < width and 0 <= sy < height and within_tol[sy, sx]:
      queue.append((sy, sx))
  if not queue:
    return visited

  if h_ok is None or v_ok is None:
    row_bytes_cache: dict[int, bytes] = {}
    while queue:
      y, x = queue.popleft()
      if visited[y, x] or not within_tol[y, x]:
        continue
      rb = row_bytes_cache.get(y)
      if rb is None:
        rb = within_tol[y].tobytes()
        row_bytes_cache[y] = rb
      r_idx = rb.find(b"\x00", x)
      right = r_idx if r_idx != -1 else width
      left = rb.rfind(b"\x00", 0, x) + 1
      visited[y, left:right] = True

      for ny in (y - 1, y + 1):
        if 0 <= ny < height:
          cand = (~visited[ny, left:right]) & within_tol[ny, left:right]
          if not cand.any():
            continue
          cb = cand.tobytes()
          pos = 0
          span_len = right - left
          while pos < span_len:
            start = cb.find(b"\x01", pos)
            if start == -1:
              break
            queue.append((ny, left + start))
            end = cb.find(b"\x00", start + 1)
            if end == -1:
              break
            pos = end + 1
    return visited

  # Edge-barrier flood fill: neighbor (p, q) is passable only if both pixels are
  # within tolerance and their local Lab gradient is below the edge threshold.
  h_break = (~within_tol[:, :-1]) | (~within_tol[:, 1:]) | (~h_ok)
  can_down = within_tol[:-1, :] & within_tol[1:, :] & v_ok
  h_break_cache: dict[int, bytes] = {}

  while queue:
    y, x = queue.popleft()
    if visited[y, x] or not within_tol[y, x]:
      continue
    if width == 1:
      left, right = 0, 1
    else:
      hb = h_break_cache.get(y)
      if hb is None:
        hb = h_break[y].tobytes()
        h_break_cache[y] = hb
      if x < width - 1:
        r_idx = hb.find(b"\x01", x)
        right = (r_idx + 1) if r_idx != -1 else width
      else:
        right = width
      if x > 0:
        l_idx = hb.rfind(b"\x01", 0, x)
        left = (l_idx + 1) if l_idx != -1 else 0
      else:
        left = 0

    visited[y, left:right] = True

    if y > 0:
      cand = (~visited[y - 1, left:right]) & can_down[y - 1, left:right]
      if cand.any():
        if right - left > 1:
          starts = cand.copy()
          starts[1:] &= ~(cand[:-1] & (~h_break[y - 1, left : right - 1]))
        else:
          starts = cand
        for offset in np.flatnonzero(starts):
          queue.append((y - 1, left + int(offset)))

    if y + 1 < height:
      cand = (~visited[y + 1, left:right]) & can_down[y, left:right]
      if cand.any():
        if right - left > 1:
          starts = cand.copy()
          starts[1:] &= ~(cand[:-1] & (~h_break[y + 1, left : right - 1]))
        else:
          starts = cand
        for offset in np.flatnonzero(starts):
          queue.append((y + 1, left + int(offset)))

  return visited


def detect_color_connected(
  rgb_array: np.ndarray,
  seeds: Sequence[ColorSeed],
  params: ColorDetectionParams | None = None,
  *,
  lab_array: np.ndarray | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
  """Detect connected regions similar to ``seeds`` with optional edge stopping & gap fill.

  Returns ``(tight_rect, roi_mask)`` where ``tight_rect`` is ``(left, top, right, bottom)``.
  """
  if params is None:
    params = ColorDetectionParams()
  height, width = rgb_array.shape[:2]
  if height == 0 or width == 0 or not seeds:
    return (0, 0, 0, 0), np.zeros((0, 0), dtype=bool)

  lab = lab_array if lab_array is not None else rgb_to_lab(rgb_array)
  tol = max(0.0, float(params.tolerance))
  seed_labs = [s.lab for s in seeds]
  seed_coords = [(s.x, s.y) for s in seeds if 0 <= s.x < width and 0 <= s.y < height]
  if not seed_coords:
    return (0, 0, 0, 0), np.zeros((0, 0), dtype=bool)

  min_dist_sq = _min_lab_distance_sq(lab, seed_labs)
  within_tol = min_dist_sq <= (tol * tol)
  for sx, sy in seed_coords:
    within_tol[sy, sx] = True

  h_ok: np.ndarray | None = None
  v_ok: np.ndarray | None = None
  if params.edge_sensitivity > 0 and width > 1 and height > 1:
    max_step = _edge_step_threshold(params.edge_sensitivity)
    max_step_sq = np.float32(max_step * max_step)
    h_diff = lab[:, 1:, :] - lab[:, :-1, :]
    v_diff = lab[1:, :, :] - lab[:-1, :, :]
    h_ok = np.sum(h_diff * h_diff, axis=-1) <= max_step_sq
    v_ok = np.sum(v_diff * v_diff, axis=-1) <= max_step_sq

  flooded = _scanline_flood_fill(within_tol, seed_coords, h_ok=h_ok, v_ok=v_ok)
  if not flooded.any():
    return (0, 0, 0, 0), np.zeros((0, 0), dtype=bool)

  # Crop to a padded bounding box so morphology runs only on the detected region.
  ys, xs = np.nonzero(flooded)
  margin = (
    max(0, params.fill_gaps)
    + max(0, params.min_thickness)
    + max(0, params.dilation)
    + 2
  )
  pad_left = max(0, int(xs.min()) - margin)
  pad_top = max(0, int(ys.min()) - margin)
  pad_right = min(width, int(xs.max()) + 1 + margin)
  pad_bottom = min(height, int(ys.max()) + 1 + margin)

  patch = flooded[pad_top:pad_bottom, pad_left:pad_right]
  if params.fill_gaps > 0:
    patch = morphological_close(patch, params.fill_gaps)
  if params.min_thickness > 1:
    patch = morphological_open(patch, params.min_thickness)
  if params.dilation > 0:
    patch = dilate_mask(patch, params.dilation)

  if not patch.any():
    return (0, 0, 0, 0), np.zeros((0, 0), dtype=bool)

  py, px = np.nonzero(patch)
  rel_top = int(py.min())
  rel_bottom = int(py.max()) + 1
  rel_left = int(px.min())
  rel_right = int(px.max()) + 1
  roi_mask = patch[rel_top:rel_bottom, rel_left:rel_right].copy()
  rect = (
    pad_left + rel_left,
    pad_top + rel_top,
    pad_left + rel_right,
    pad_top + rel_bottom,
  )
  return rect, roi_mask


def detect_color_in_rect(
  rgb_array: np.ndarray,
  rect: tuple[int, int, int, int],
  seeds: Sequence[ColorSeed],
  params: ColorDetectionParams | None = None,
  *,
  lab_array: np.ndarray | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
  """Detect all pixels inside ``rect`` similar in CIELAB color to ``seeds``."""
  if params is None:
    params = ColorDetectionParams(scope="rect")

  height, width = rgb_array.shape[:2]
  left, top, right, bottom = clamp_rect(rect, width, height)
  if left >= right or top >= bottom:
    return (left, top, right, bottom), np.zeros((0, 0), dtype=bool)
  if not seeds:
    return (left, top, right, bottom), np.zeros(
      (bottom - top, right - left), dtype=bool
    )

  context = (
    max(0, params.fill_gaps) + max(0, params.min_thickness) + max(0, params.dilation)
  )
  pad_left = max(0, left - context)
  pad_top = max(0, top - context)
  pad_right = min(width, right + context)
  pad_bottom = min(height, bottom + context)

  if lab_array is not None:
    lab_patch = lab_array[pad_top:pad_bottom, pad_left:pad_right]
  else:
    lab_patch = rgb_to_lab(rgb_array[pad_top:pad_bottom, pad_left:pad_right])

  tol = max(0.0, float(params.tolerance))
  seed_labs = [s.lab for s in seeds]
  candidates = _min_lab_distance_sq(lab_patch, seed_labs) <= (tol * tol)

  if params.fill_gaps > 0:
    candidates = morphological_close(candidates, params.fill_gaps)
  if params.min_thickness > 1:
    candidates = morphological_open(candidates, params.min_thickness)
  if params.dilation > 0:
    candidates = dilate_mask(candidates, params.dilation)

  rel_left = left - pad_left
  rel_top = top - pad_top
  roi_mask = candidates[
    rel_top : rel_top + (bottom - top),
    rel_left : rel_left + (right - left),
  ].copy()
  return (left, top, right, bottom), roi_mask


def clamp_rect(
  rect: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
  """Normalize and clamp ``(left, top, right, bottom)`` to ``[0, width] x [0, height]``."""
  x0, y0, x1, y1 = rect
  left = max(0, min(width, min(x0, x1)))
  right = max(0, min(width, max(x0, x1)))
  top = max(0, min(height, min(y0, y1)))
  bottom = max(0, min(height, max(y0, y1)))
  return left, top, right, bottom


def detect_censor_in_rect(
  rgb_array: np.ndarray,
  rect: tuple[int, int, int, int],
  params: DetectionParams | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
  """Detect black and/or white censor pixels inside ``rect`` of an RGB uint8 array.

  Returns ``(clamped_rect, roi_mask)`` where ``roi_mask`` has shape
  ``(bottom - top, right - left)`` and dtype ``bool``.
  """
  if params is None:
    params = DetectionParams()
  if params.mode not in ("black", "white", "both"):
    raise ValueError(f"Unsupported detection mode: {params.mode!r}")

  height, width = rgb_array.shape[:2]
  left, top, right, bottom = clamp_rect(rect, width, height)
  if left >= right or top >= bottom:
    return (left, top, right, bottom), np.zeros((0, 0), dtype=bool)

  # Include real image context around the selection so morphological opening
  # does not clip bars touching the rectangle border.
  context = max(0, params.min_thickness) + max(0, params.dilation)
  pad_left = max(0, left - context)
  pad_top = max(0, top - context)
  pad_right = min(width, right + context)
  pad_bottom = min(height, bottom + context)

  patch = rgb_array[pad_top:pad_bottom, pad_left:pad_right]
  r = patch[..., 0].astype(np.int32)
  g = patch[..., 1].astype(np.int32)
  b = patch[..., 2].astype(np.int32)

  cmax = np.maximum(np.maximum(r, g), b)
  cmin = np.minimum(np.minimum(r, g), b)
  spread = cmax - cmin
  # Rec.601 luminance in [0, 255]
  luma = (77 * r + 150 * g + 29 * b) >> 8
  achromatic = spread <= params.max_saturation

  candidates = np.zeros(patch.shape[:2], dtype=bool)
  if params.mode in ("black", "both"):
    black = achromatic & (luma <= params.black_threshold)
    if params.min_thickness > 1:
      black = morphological_open(black, params.min_thickness)
    candidates |= black
  if params.mode in ("white", "both"):
    white = achromatic & (luma >= params.white_threshold)
    if params.min_thickness > 1:
      white = morphological_open(white, params.min_thickness)
    candidates |= white

  if params.dilation > 0:
    candidates = dilate_mask(candidates, params.dilation)

  rel_left = left - pad_left
  rel_top = top - pad_top
  roi_mask = candidates[
    rel_top : rel_top + (bottom - top),
    rel_left : rel_left + (right - left),
  ].copy()
  return (left, top, right, bottom), roi_mask


def apply_mask_to_image(
  image: Image.Image,
  mask: np.ndarray,
  mask_color: tuple[int, int, int] = (0, 255, 0),
) -> Image.Image:
  """Return a copy of ``image`` with ``mask`` pixels painted in ``mask_color``."""
  if mask.shape != (image.height, image.width):
    raise ValueError(
      f"Mask shape {mask.shape} does not match image size {(image.height, image.width)}."
    )
  has_alpha = "A" in image.getbands() or "transparency" in image.info
  rgb = np.asarray(image.convert("RGB")).copy()
  rgb[mask] = np.asarray(mask_color, dtype=np.uint8)
  result = Image.fromarray(rgb, mode="RGB")
  if has_alpha:
    result.putalpha(image.convert("RGBA").getchannel("A"))
  return result
