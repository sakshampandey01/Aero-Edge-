"""Classical image processing & synthetic degradation layer for AeroEdge.

ZERO-PYTORCH GUARANTEE:
This module depends strictly on the Python standard library, NumPy, and OpenCV
(with lazy PyYAML import only inside ``load_preprocess_config``). It must never
import ``torch``, ``torchvision``, or ``ultralytics``.

Provides:
1. Adaptive CIE LAB CLAHE dehazing & contrast enhancement.
2. Aspect-ratio-preserving letterboxing with exact per-axis scale metadata.
3. Exact forward/inverse coordinate mapping for axis-aligned (xyxy) and
   oriented bounding boxes (xywhr).
4. Rotated OBB polygon conversion and rendering via ``cv2.boxPoints`` /
   ``cv2.drawContours``.
5. NCHW float32 RGB blob conversion for ONNX Runtime.
6. Deterministic synthetic degradation generators (atmospheric haze, linear
   motion blur, Gaussian sensor noise) for robustness benchmarking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Data structures & configuration
# ---------------------------------------------------------------------------

VALID_SCORE_METHODS = ("dark_channel_contrast", "dark_channel", "luminance_std")


@dataclass(frozen=True)
class LetterboxMeta:
    """Exact geometry captured during aspect-ratio-preserving letterboxing."""

    orig_h: int
    orig_w: int
    target_h: int
    target_w: int
    new_h: int
    new_w: int
    scale: float
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int
    pad_right: int
    pad_bottom: int


@dataclass(frozen=True)
class ClaheConfig:
    """Parameters governing adaptive CIE LAB CLAHE enhancement."""

    enabled: bool = True
    clip_limit: float = 2.5
    tile_grid_size: tuple[int, int] = (8, 8)
    adaptive: bool = True
    score_method: str = "dark_channel_contrast"
    downsample_max_dim: int = 160
    low_threshold: float = 0.25
    high_threshold: float = 0.65
    max_strength: float = 1.0


@dataclass(frozen=True)
class PreprocessConfig:
    """End-to-end preprocessing configuration."""

    input_size: tuple[int, int] = (640, 640)  # (height, width)
    pad_value: tuple[int, int, int] = (114, 114, 114)  # BGR
    allow_upscale: bool = True
    normalize: bool = True
    clahe: ClaheConfig = field(default_factory=ClaheConfig)


@dataclass(frozen=True)
class PreprocessResult:
    """Output bundle produced by full preprocessing pipeline."""

    blob: np.ndarray
    meta: LetterboxMeta
    enhanced_bgr: np.ndarray
    letterboxed_bgr: np.ndarray
    haze_score: float
    clahe_alpha: float


def load_preprocess_config(config_path: str | Path) -> PreprocessConfig:
    """Load ``PreprocessConfig`` from the ``preprocess`` section of a YAML file."""
    import yaml  # Lazy import so callers without config files stay minimal

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    prep = raw.get("preprocess", {})
    clahe_raw = prep.get("clahe", {})

    input_size_raw = prep.get("input_size", [640, 640])
    pad_value_raw = prep.get("pad_value", [114, 114, 114])
    tile_grid_raw = clahe_raw.get("tile_grid_size", [8, 8])

    clahe_cfg = ClaheConfig(
        enabled=bool(clahe_raw.get("enabled", True)),
        clip_limit=float(clahe_raw.get("clip_limit", 2.5)),
        tile_grid_size=(int(tile_grid_raw[0]), int(tile_grid_raw[1])),
        adaptive=bool(clahe_raw.get("adaptive", True)),
        score_method=str(clahe_raw.get("score_method", "dark_channel_contrast")),
        downsample_max_dim=int(clahe_raw.get("downsample_max_dim", 160)),
        low_threshold=float(clahe_raw.get("low_threshold", 0.25)),
        high_threshold=float(clahe_raw.get("high_threshold", 0.65)),
        max_strength=float(clahe_raw.get("max_strength", 1.0)),
    )
    return PreprocessConfig(
        input_size=(int(input_size_raw[0]), int(input_size_raw[1])),
        pad_value=(int(pad_value_raw[0]), int(pad_value_raw[1]), int(pad_value_raw[2])),
        allow_upscale=bool(prep.get("allow_upscale", True)),
        normalize=bool(prep.get("normalize", True)),
        clahe=clahe_cfg,
    )


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_bgr_uint8(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(image).__name__}.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected BGR image with shape (H, W, 3), got {image.shape}."
        )
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"Image dimensions must be non-zero, got {image.shape}.")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image dtype, got {image.dtype}.")


# ---------------------------------------------------------------------------
# Adaptive CIE LAB CLAHE dehazing & contrast enhancement
# ---------------------------------------------------------------------------


def _downsample_thumbnail(bgr: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if max_dim <= 0 or longest <= max_dim:
        return bgr
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_haze_contrast_score(
    bgr: np.ndarray,
    method: str = "dark_channel_contrast",
    downsample_max_dim: int = 160,
) -> float:
    """Compute a normalized haze/low-contrast score in ``[0.0, 1.0]``.

    Higher values indicate stronger atmospheric haze or flatter contrast
    (more benefit from CLAHE enhancement). Lower values indicate crisp,
    high-contrast daytime imagery.
    """
    _validate_bgr_uint8(bgr)
    if method not in VALID_SCORE_METHODS:
        raise ValueError(
            f"Unsupported score_method '{method}'. Choose from {VALID_SCORE_METHODS}."
        )

    thumb = _downsample_thumbnail(bgr, downsample_max_dim)

    dark_score = 0.0
    if method in ("dark_channel", "dark_channel_contrast"):
        dark_channel = np.min(thumb, axis=2)
        dark_score = float(np.mean(dark_channel) / 255.0)

    low_contrast_score = 0.0
    if method in ("luminance_std", "dark_channel_contrast"):
        lab_thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2LAB)
        l_chan = lab_thumb[:, :, 0]
        p5, p95 = np.percentile(l_chan, (5.0, 95.0))
        contrast_spread = float(np.clip((p95 - p5) / 255.0, 0.0, 1.0))
        low_contrast_score = 1.0 - contrast_spread

    if method == "dark_channel":
        score = dark_score
    elif method == "luminance_std":
        score = low_contrast_score
    else:
        score = 0.5 * dark_score + 0.5 * low_contrast_score

    return float(np.clip(score, 0.0, 1.0))


def compute_adaptive_alpha(
    score: float,
    low_threshold: float = 0.25,
    high_threshold: float = 0.65,
    max_strength: float = 1.0,
) -> float:
    """Map a haze/contrast score smoothly to a CLAHE blend weight ``alpha``."""
    if high_threshold <= low_threshold:
        raise ValueError(
            f"high_threshold ({high_threshold}) must be > low_threshold ({low_threshold})."
        )
    if not (0.0 <= max_strength <= 1.0):
        raise ValueError(f"max_strength must be in [0.0, 1.0], got {max_strength}.")
    if score <= low_threshold:
        return 0.0
    if score >= high_threshold:
        return float(max_strength)
    ratio = (score - low_threshold) / (high_threshold - low_threshold)
    return float(ratio * max_strength)


def apply_adaptive_clahe(
    bgr: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
    adaptive: bool = True,
    score_method: str = "dark_channel_contrast",
    downsample_max_dim: int = 160,
    low_threshold: float = 0.25,
    high_threshold: float = 0.65,
    max_strength: float = 1.0,
    clahe: cv2.CLAHE | None = None,
) -> tuple[np.ndarray, float, float]:
    """Apply CLAHE strictly to the CIE LAB luminance (``L``) channel.

    When ``adaptive=True``, computes a lightweight haze/contrast score on a
    downsampled thumbnail and blends proportionally between original ``L`` and
    CLAHE-equalized ``L``. If ``alpha == 0.0``, skips CLAHE entirely to avoid
    amplifying sensor noise on already-crisp footage.

    Returns:
        Tuple of ``(enhanced_bgr, haze_score, applied_alpha)``.
    """
    _validate_bgr_uint8(bgr)

    if adaptive:
        score = compute_haze_contrast_score(
            bgr, method=score_method, downsample_max_dim=downsample_max_dim
        )
        alpha = compute_adaptive_alpha(
            score,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
            max_strength=max_strength,
        )
    else:
        score = compute_haze_contrast_score(
            bgr, method=score_method, downsample_max_dim=downsample_max_dim
        )
        alpha = float(np.clip(max_strength, 0.0, 1.0))

    if alpha == 0.0:
        return bgr.copy(), score, 0.0

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    clahe_obj = (
        clahe
        if clahe is not None
        else cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    )
    l_clahe = clahe_obj.apply(l_chan)

    if alpha >= 1.0:
        l_out = l_clahe
    else:
        l_blend = (1.0 - alpha) * l_chan.astype(np.float32) + alpha * l_clahe.astype(
            np.float32
        )
        l_out = np.clip(np.rint(l_blend), 0, 255).astype(np.uint8)

    merged = cv2.merge((l_out, a_chan, b_chan))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced, score, alpha


# ---------------------------------------------------------------------------
# Aspect-ratio-preserving letterboxing & exact coordinate mapping
# ---------------------------------------------------------------------------


def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    pad_value: tuple[int, int, int] = (114, 114, 114),
    allow_upscale: bool = True,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize and pad an image to ``target_size`` while preserving aspect ratio.

    Args:
        image: Input BGR image ``(H, W, 3)`` uint8.
        target_size: Target canvas dimensions ``(target_h, target_w)``.
        pad_value: Constant BGR fill color for borders.
        allow_upscale: If False, never enlarges images smaller than target.

    Returns:
        Tuple of ``(padded_image, LetterboxMeta)``.
    """
    _validate_bgr_uint8(image)
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}.")

    orig_h, orig_w = image.shape[:2]
    r = min(target_h / orig_h, target_w / orig_w)
    if not allow_upscale:
        r = min(r, 1.0)

    new_w = max(1, int(round(orig_w * r)))
    new_h = max(1, int(round(orig_h * r)))

    scale_x = new_w / float(orig_w)
    scale_y = new_h / float(orig_h)

    if new_w != orig_w or new_h != orig_h:
        interp = cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    else:
        resized = image.copy()

    dw = target_w - new_w
    dh = target_h - new_h
    pad_left = dw // 2
    pad_right = dw - pad_left
    pad_top = dh // 2
    pad_bottom = dh - pad_top

    if dw > 0 or dh > 0:
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=pad_value,
        )
    else:
        padded = resized

    meta = LetterboxMeta(
        orig_h=orig_h,
        orig_w=orig_w,
        target_h=target_h,
        target_w=target_w,
        new_h=new_h,
        new_w=new_w,
        scale=float(r),
        scale_x=float(scale_x),
        scale_y=float(scale_y),
        pad_x=int(pad_left),
        pad_y=int(pad_top),
        pad_right=int(pad_right),
        pad_bottom=int(pad_bottom),
    )
    return padded, meta


def _as_box_array(boxes: np.ndarray, expected_cols: int, name: str) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != expected_cols:
        raise ValueError(
            f"Expected {name} with shape (N, {expected_cols}), got {arr.shape}."
        )
    return arr


def forward_map_boxes(boxes_xyxy: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Project raw-frame ``(N, 4)`` ``xyxy`` boxes into letterboxed space."""
    arr = _as_box_array(boxes_xyxy, 4, "boxes_xyxy")
    if arr.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)

    mapped = arr.copy()
    mapped[:, [0, 2]] = mapped[:, [0, 2]] * meta.scale_x + meta.pad_x
    mapped[:, [1, 3]] = mapped[:, [1, 3]] * meta.scale_y + meta.pad_y
    return mapped.astype(np.float32)


def inverse_map_boxes(
    boxes_xyxy: np.ndarray,
    meta: LetterboxMeta,
    clip: bool = True,
) -> np.ndarray:
    """Project letterboxed ``(N, 4)`` ``xyxy`` boxes back to raw frame space.

    Uses exact per-axis scales (``meta.scale_x``, ``meta.scale_y``) derived from
    the rounded resized dimensions so round-trip error stays sub-pixel even on
    extreme aspect ratios.
    """
    arr = _as_box_array(boxes_xyxy, 4, "boxes_xyxy")
    if arr.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)

    mapped = arr.copy()
    mapped[:, [0, 2]] = (mapped[:, [0, 2]] - meta.pad_x) / meta.scale_x
    mapped[:, [1, 3]] = (mapped[:, [1, 3]] - meta.pad_y) / meta.scale_y

    if clip:
        mapped[:, [0, 2]] = np.clip(mapped[:, [0, 2]], 0.0, float(meta.orig_w))
        mapped[:, [1, 3]] = np.clip(mapped[:, [1, 3]], 0.0, float(meta.orig_h))

    return mapped.astype(np.float32)


def forward_map_obb_boxes(boxes_xywhr: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Project raw-frame ``(N, 5)`` ``[cx, cy, w, h, angle_rad]`` into letterbox."""
    arr = _as_box_array(boxes_xywhr, 5, "boxes_xywhr")
    if arr.shape[0] == 0:
        return np.empty((0, 5), dtype=np.float32)

    mapped = arr.copy()
    mapped[:, 0] = mapped[:, 0] * meta.scale_x + meta.pad_x
    mapped[:, 1] = mapped[:, 1] * meta.scale_y + meta.pad_y
    mapped[:, 2] = mapped[:, 2] * meta.scale_x
    mapped[:, 3] = mapped[:, 3] * meta.scale_y
    return mapped.astype(np.float32)


def inverse_map_obb_boxes(boxes_xywhr: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Project letterboxed ``(N, 5)`` ``[cx, cy, w, h, angle_rad]`` back to raw frame."""
    arr = _as_box_array(boxes_xywhr, 5, "boxes_xywhr")
    if arr.shape[0] == 0:
        return np.empty((0, 5), dtype=np.float32)

    mapped = arr.copy()
    mapped[:, 0] = (mapped[:, 0] - meta.pad_x) / meta.scale_x
    mapped[:, 1] = (mapped[:, 1] - meta.pad_y) / meta.scale_y
    mapped[:, 2] = mapped[:, 2] / meta.scale_x
    mapped[:, 3] = mapped[:, 3] / meta.scale_y
    return mapped.astype(np.float32)


# ---------------------------------------------------------------------------
# Rotated polygon conversion & rendering (Satellite OBB Mode)
# ---------------------------------------------------------------------------


def obb_to_polygon(
    cx: float,
    cy: float,
    w: float,
    h: float,
    angle_rad: float,
) -> np.ndarray:
    """Convert an oriented box ``(cx, cy, w, h, angle_rad)`` to ``(4, 2)`` corners."""
    angle_deg = float(np.degrees(angle_rad))
    rect = ((float(cx), float(cy)), (float(w), float(h)), angle_deg)
    corners = cv2.boxPoints(rect)
    return np.asarray(corners, dtype=np.float32)


def draw_obb_polygons(
    frame: np.ndarray,
    boxes_xywhr: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 180),
    thickness: int = 2,
    labels: Sequence[str] | None = None,
) -> np.ndarray:
    """Render rotated OBB detections onto a copy of ``frame`` using ``drawContours``."""
    _validate_bgr_uint8(frame)
    arr = _as_box_array(boxes_xywhr, 5, "boxes_xywhr")
    canvas = frame.copy()

    if labels is not None and len(labels) != arr.shape[0]:
        raise ValueError(
            f"Length of labels ({len(labels)}) must match boxes ({arr.shape[0]})."
        )

    for idx, (cx, cy, w, h, angle_rad) in enumerate(arr):
        poly = obb_to_polygon(cx, cy, w, h, angle_rad)
        contour = np.rint(poly).astype(np.int32).reshape((-1, 1, 2))
        cv2.drawContours(canvas, [contour], 0, color, thickness, lineType=cv2.LINE_AA)

        if labels is not None:
            top_idx = int(np.argmin(poly[:, 1]))
            tx = int(np.clip(poly[top_idx, 0], 0, canvas.shape[1] - 1))
            ty = int(np.clip(poly[top_idx, 1] - 6, 12, canvas.shape[0] - 4))
            cv2.putText(
                canvas,
                labels[idx],
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                lineType=cv2.LINE_AA,
            )

    return canvas


# ---------------------------------------------------------------------------
# Tensor conversion & reusable pipeline
# ---------------------------------------------------------------------------


def image_to_nchw_blob(bgr: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Convert a BGR ``uint8`` image ``(H, W, 3)`` to contiguous RGB NCHW float32."""
    _validate_bgr_uint8(bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32)
    if normalize:
        arr *= 1.0 / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, ...])


class PreprocessPipeline:
    """Reusable preprocessing pipeline caching the OpenCV CLAHE instance."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config if config is not None else PreprocessConfig()
        self._clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe.clip_limit,
            tileGridSize=self.config.clahe.tile_grid_size,
        )

    def __call__(
        self,
        bgr: np.ndarray,
        enable_clahe: bool | None = None,
    ) -> PreprocessResult:
        _validate_bgr_uint8(bgr)
        use_clahe = self.config.clahe.enabled if enable_clahe is None else enable_clahe

        if use_clahe:
            c = self.config.clahe
            enhanced, haze_score, clahe_alpha = apply_adaptive_clahe(
                bgr,
                clip_limit=c.clip_limit,
                tile_grid_size=c.tile_grid_size,
                adaptive=c.adaptive,
                score_method=c.score_method,
                downsample_max_dim=c.downsample_max_dim,
                low_threshold=c.low_threshold,
                high_threshold=c.high_threshold,
                max_strength=c.max_strength,
                clahe=self._clahe,
            )
        else:
            enhanced = bgr.copy()
            haze_score = 0.0
            clahe_alpha = 0.0

        letterboxed, meta = letterbox(
            enhanced,
            target_size=self.config.input_size,
            pad_value=self.config.pad_value,
            allow_upscale=self.config.allow_upscale,
        )
        blob = image_to_nchw_blob(letterboxed, normalize=self.config.normalize)

        return PreprocessResult(
            blob=blob,
            meta=meta,
            enhanced_bgr=enhanced,
            letterboxed_bgr=letterboxed,
            haze_score=haze_score,
            clahe_alpha=clahe_alpha,
        )


def preprocess_frame(
    bgr: np.ndarray,
    config: PreprocessConfig | None = None,
    enable_clahe: bool | None = None,
) -> PreprocessResult:
    """Convenience single-call wrapper around ``PreprocessPipeline``."""
    return PreprocessPipeline(config)(bgr, enable_clahe=enable_clahe)


# ---------------------------------------------------------------------------
# Synthetic degradation test harness
# ---------------------------------------------------------------------------


def add_atmospheric_haze(
    bgr: np.ndarray,
    severity: float = 0.5,
    atmospheric_light: Iterable[float] = (235.0, 235.0, 235.0),
    depth_gradient: bool = False,
) -> np.ndarray:
    """Simulate atmospheric haze using alpha-blended atmospheric scattering.

    Formula: ``I_hazy = t * I + (1 - t) * A``, where ``t = 1 - severity`` (or a
    vertical top-to-bottom depth ramp when ``depth_gradient=True``).
    """
    _validate_bgr_uint8(bgr)
    if not (0.0 <= severity <= 1.0):
        raise ValueError(f"severity must be in [0.0, 1.0], got {severity}.")
    if severity == 0.0:
        return bgr.copy()

    atm = np.asarray(list(atmospheric_light), dtype=np.float32)
    if atm.shape != (3,):
        raise ValueError(
            f"atmospheric_light must contain 3 BGR values, got shape {atm.shape}."
        )

    img_f = bgr.astype(np.float32)
    if depth_gradient:
        h = bgr.shape[0]
        # Stronger haze near the top (horizon), lighter near the bottom (nadir)
        ramp = np.linspace(1.0, 0.35, h, dtype=np.float32)[:, np.newaxis, np.newaxis]
        transmission = np.clip(1.0 - severity * ramp, 0.0, 1.0)
    else:
        transmission = 1.0 - float(severity)

    hazy = transmission * img_f + (1.0 - transmission) * atm.reshape(1, 1, 3)
    return np.clip(np.rint(hazy), 0, 255).astype(np.uint8)


def build_motion_blur_kernel(kernel_size: int = 15, angle_deg: float = 0.0) -> np.ndarray:
    """Construct a normalized directional linear motion-blur PSF kernel."""
    k = int(kernel_size)
    if k < 3 or k % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}.")

    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0

    center = (k / 2.0 - 0.5, k / 2.0 - 0.5)
    rot_mat = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    rotated = cv2.warpAffine(kernel, rot_mat, (k, k), flags=cv2.INTER_LINEAR)

    total = float(rotated.sum())
    if total <= 1e-8:
        rotated[k // 2, k // 2] = 1.0
        total = 1.0
    return rotated / total


def add_motion_blur(
    bgr: np.ndarray,
    kernel_size: int = 15,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Apply directional linear motion blur to a BGR ``uint8`` frame."""
    _validate_bgr_uint8(bgr)
    kernel = build_motion_blur_kernel(kernel_size=kernel_size, angle_deg=angle_deg)
    return cv2.filter2D(bgr, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REPLICATE)


def add_gaussian_noise(
    bgr: np.ndarray,
    sigma: float = 15.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add reproducible zero-mean Gaussian sensor noise with std ``sigma``."""
    _validate_bgr_uint8(bgr)
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0.0, got {sigma}.")
    if sigma == 0.0:
        return bgr.copy()

    generator = rng if rng is not None else np.random.default_rng(seed)
    noise = generator.normal(loc=0.0, scale=float(sigma), size=bgr.shape).astype(
        np.float32
    )
    noisy = bgr.astype(np.float32) + noise
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def apply_degradation(
    bgr: np.ndarray,
    haze_severity: float = 0.0,
    blur_kernel: int = 0,
    blur_angle: float = 0.0,
    noise_sigma: float = 0.0,
    atmospheric_light: Iterable[float] = (235.0, 235.0, 235.0),
    depth_gradient: bool = False,
    seed: int | None = None,
) -> np.ndarray:
    """Compose degradations in physical order: Haze -> Motion Blur -> Noise."""
    out = bgr.copy()
    if haze_severity > 0.0:
        out = add_atmospheric_haze(
            out,
            severity=haze_severity,
            atmospheric_light=atmospheric_light,
            depth_gradient=depth_gradient,
        )
    if blur_kernel > 0:
        out = add_motion_blur(out, kernel_size=blur_kernel, angle_deg=blur_angle)
    if noise_sigma > 0.0:
        out = add_gaussian_noise(out, sigma=noise_sigma, seed=seed)
    return out
