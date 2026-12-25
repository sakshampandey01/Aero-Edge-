"""Unit tests for AeroEdge classical preprocessing & synthetic degradation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocess import (
    PreprocessConfig,
    PreprocessPipeline,
    add_atmospheric_haze,
    add_gaussian_noise,
    add_motion_blur,
    apply_adaptive_clahe,
    apply_degradation,
    build_motion_blur_kernel,
    compute_adaptive_alpha,
    compute_haze_contrast_score,
    draw_obb_polygons,
    forward_map_boxes,
    forward_map_obb_boxes,
    image_to_nchw_blob,
    inverse_map_boxes,
    inverse_map_obb_boxes,
    letterbox,
    load_preprocess_config,
    obb_to_polygon,
    preprocess_frame,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers for deterministic synthetic images
# ---------------------------------------------------------------------------


def _make_crisp_scene(height: int = 360, width: int = 640) -> np.ndarray:
    """High-contrast scene with vivid primaries, black shadows, and crisp edges."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Four high-contrast quadrants + bright shapes
    hh, hw = height // 2, width // 2
    img[:hh, :hw] = (15, 20, 220)   # rich red
    img[:hh, hw:] = (20, 210, 25)   # rich green
    img[hh:, :hw] = (230, 30, 15)   # rich blue
    img[hh:, hw:] = (12, 12, 12)    # deep black
    cv2.rectangle(img, (hw - 60, hh - 40), (hw + 60, hh + 40), (255, 255, 255), -1)
    cv2.circle(img, (hw // 2, hh // 2), 35, (0, 255, 255), -1)
    return img


def _make_textured_scene(height: int = 256, width: int = 384, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 80, dtype=np.uint8)
    for _ in range(40):
        x1, y1 = int(rng.integers(0, width - 20)), int(rng.integers(0, height - 20))
        x2, y2 = x1 + int(rng.integers(8, 50)), y1 + int(rng.integers(8, 50))
        color = tuple(int(c) for c in rng.integers(10, 245, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    return img


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch guardrail & config loading
# ---------------------------------------------------------------------------


def test_zero_pytorch_imports_in_preprocess() -> None:
    code = (
        "import sys; import src.preprocess; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'torchvision' not in sys.modules, 'torchvision leaked!'; "
        "assert 'ultralytics' not in sys.modules, 'ultralytics leaked!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"


def test_load_app_config() -> None:
    cfg = load_preprocess_config(REPO_ROOT / "configs" / "app_config.yaml")
    assert cfg.input_size == (640, 640)
    assert cfg.pad_value == (114, 114, 114)
    assert cfg.clahe.enabled is True
    assert cfg.clahe.tile_grid_size == (8, 8)


# ---------------------------------------------------------------------------
# 2. Letterboxing & exact round-trip coordinate accuracy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("orig_h", "orig_w", "target_size"),
    [
        (1080, 1920, (640, 640)),  # 16:9 HD landscape
        (2160, 3840, (640, 640)),  # 4K UHD landscape
        (2160, 3840, (960, 960)),  # 4K UHD -> 960
        (1920, 1080, (640, 640)),  # 9:16 portrait
        (640, 640, (640, 640)),    # exact square match
        (799, 1333, (640, 640)),   # odd prime-ish dimensions
        (300, 4000, (640, 640)),   # extreme wide panorama
        (4000, 300, (640, 640)),   # extreme tall strip
        (80, 120, (640, 640)),     # small frame requiring upscale
        (1080, 1920, (640, 960)),  # rectangular target canvas
    ],
)
def test_letterbox_geometry_and_round_trip(
    orig_h: int,
    orig_w: int,
    target_size: tuple[int, int],
) -> None:
    img = np.full((orig_h, orig_w, 3), 200, dtype=np.uint8)
    pad_color = (114, 114, 114)
    padded, meta = letterbox(img, target_size=target_size, pad_value=pad_color)

    target_h, target_w = target_size
    assert padded.shape == (target_h, target_w, 3)
    assert meta.pad_x + meta.new_w + meta.pad_right == target_w
    assert meta.pad_y + meta.new_h + meta.pad_bottom == target_h

    # Check border padding pixel value when border exists
    if meta.pad_y > 0:
        assert tuple(padded[0, target_w // 2]) == pad_color
    if meta.pad_x > 0:
        assert tuple(padded[target_h // 2, 0]) == pad_color

    # Interior image pixels preserved as 200 (away from interpolation border)
    center_px = padded[meta.pad_y + meta.new_h // 2, meta.pad_x + meta.new_w // 2]
    assert tuple(center_px) == (200, 200, 200)

    # Synthetic boxes spanning corners, center, and tiny 15x15 aerial targets
    boxes = np.array(
        [
            [0.0, 0.0, float(orig_w), float(orig_h)],
            [orig_w * 0.25, orig_h * 0.25, orig_w * 0.75, orig_h * 0.75],
            [orig_w * 0.5, orig_h * 0.5, min(float(orig_w), orig_w * 0.5 + 15.0), min(float(orig_h), orig_h * 0.5 + 15.0)],
            [12.345, 7.891, min(float(orig_w), 27.345), min(float(orig_h), 22.891)],
        ],
        dtype=np.float32,
    )
    in_model = forward_map_boxes(boxes, meta)
    recovered = inverse_map_boxes(in_model, meta, clip=False)
    max_err = float(np.max(np.abs(recovered - boxes)))
    assert max_err < 1e-3, f"Round-trip error {max_err} px exceeded tolerance"


def test_letterbox_no_upscale() -> None:
    img = np.full((120, 200, 3), 50, dtype=np.uint8)
    padded, meta = letterbox(img, target_size=(640, 640), allow_upscale=False)
    assert padded.shape == (640, 640, 3)
    assert meta.scale == pytest.approx(1.0)
    assert meta.new_h == 120 and meta.new_w == 200
    assert meta.pad_x == 220 and meta.pad_y == 260


def test_inverse_map_boxes_clipping_and_empty() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    _, meta = letterbox(img, target_size=(640, 640))

    empty = np.empty((0, 4), dtype=np.float32)
    assert inverse_map_boxes(empty, meta).shape == (0, 4)
    assert forward_map_boxes(empty, meta).shape == (0, 4)

    out_of_bounds = np.array([[-50.0, -20.0, 900.0, 900.0]], dtype=np.float32)
    clipped = inverse_map_boxes(out_of_bounds, meta, clip=True)
    assert clipped[0, 0] == pytest.approx(0.0)
    assert clipped[0, 1] == pytest.approx(0.0)
    assert clipped[0, 2] == pytest.approx(200.0)
    assert clipped[0, 3] == pytest.approx(100.0)


def test_inverse_map_boxes_rejects_bad_shape() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    _, meta = letterbox(img, target_size=(640, 640))
    with pytest.raises(ValueError, match="shape"):
        inverse_map_boxes(np.zeros((3, 5), dtype=np.float32), meta)


# ---------------------------------------------------------------------------
# 3. Oriented Bounding Box (OBB) mapping & rendering
# ---------------------------------------------------------------------------


def test_obb_round_trip_polygon_and_render() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _, meta = letterbox(frame, target_size=(640, 640))

    obb = np.array(
        [
            [320.5, 240.25, 80.0, 24.0, 0.45],
            [900.0, 510.0, 40.0, 16.0, -1.1],
        ],
        dtype=np.float32,
    )
    mapped = forward_map_obb_boxes(obb, meta)
    recovered = inverse_map_obb_boxes(mapped, meta)
    assert np.max(np.abs(recovered - obb)) < 1e-3

    # Empty passthrough
    assert inverse_map_obb_boxes(np.empty((0, 5), dtype=np.float32), meta).shape == (0, 5)

    # Polygon geometry check
    poly = obb_to_polygon(100.0, 100.0, 60.0, 20.0, 0.5)
    assert poly.shape == (4, 2)
    edge_lengths = sorted(
        float(np.linalg.norm(poly[(i + 1) % 4] - poly[i])) for i in range(4)
    )
    assert edge_lengths[0] == pytest.approx(20.0, abs=0.05)
    assert edge_lengths[2] == pytest.approx(60.0, abs=0.05)

    rendered = draw_obb_polygons(frame, obb, labels=["ship 0.91", "plane 0.88"])
    assert rendered.shape == frame.shape
    assert np.any(rendered != frame)
    assert np.all(frame == 0)  # original not mutated


# ---------------------------------------------------------------------------
# 4. Adaptive CIE LAB CLAHE
# ---------------------------------------------------------------------------


def test_adaptive_clahe_skips_crisp_and_enhances_hazy() -> None:
    crisp = _make_crisp_scene()
    crisp_copy = crisp.copy()
    crisp_score = compute_haze_contrast_score(crisp)
    out_crisp, score_ret, alpha_crisp = apply_adaptive_clahe(
        crisp, adaptive=True, low_threshold=0.25, high_threshold=0.65
    )
    assert np.array_equal(crisp, crisp_copy)  # immutability
    assert crisp_score == pytest.approx(score_ret)
    assert alpha_crisp == pytest.approx(0.0)
    assert np.array_equal(out_crisp, crisp)

    # Use a textured scene for contrast-gain verification so each 8x8 CLAHE
    # tile contains real multi-tone local structure (as in aerial imagery).
    textured = _make_textured_scene()
    hazy_tex = add_atmospheric_haze(textured, severity=0.65)
    assert compute_haze_contrast_score(hazy_tex) > compute_haze_contrast_score(textured) + 0.25

    out_hazy, _, alpha_hazy = apply_adaptive_clahe(
        hazy_tex, adaptive=True, low_threshold=0.25, high_threshold=0.65
    )
    assert alpha_hazy > 0.5

    # Luminance contrast (std) should strictly improve after dehazing CLAHE
    l_hazy = cv2.cvtColor(hazy_tex, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    l_out = cv2.cvtColor(out_hazy, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    assert float(np.std(l_out)) > float(np.std(l_hazy))

    # Chromaticity channels A/B remain closely preserved (small uint8 rounding only)
    ab_hazy = cv2.cvtColor(hazy_tex, cv2.COLOR_BGR2LAB)[:, :, 1:].astype(np.float32)
    ab_out = cv2.cvtColor(out_hazy, cv2.COLOR_BGR2LAB)[:, :, 1:].astype(np.float32)
    assert float(np.mean(np.abs(ab_out - ab_hazy))) < 2.5


def test_adaptive_alpha_ramp() -> None:
    assert compute_adaptive_alpha(0.1, 0.25, 0.65, 1.0) == pytest.approx(0.0)
    assert compute_adaptive_alpha(0.25, 0.25, 0.65, 1.0) == pytest.approx(0.0)
    assert compute_adaptive_alpha(0.45, 0.25, 0.65, 1.0) == pytest.approx(0.5)
    assert compute_adaptive_alpha(0.65, 0.25, 0.65, 1.0) == pytest.approx(1.0)
    assert compute_adaptive_alpha(0.95, 0.25, 0.65, 0.8) == pytest.approx(0.8)


@pytest.mark.parametrize("method", ["dark_channel_contrast", "dark_channel", "luminance_std"])
def test_haze_score_methods_bounded(method: str) -> None:
    scene = _make_textured_scene()
    s_clean = compute_haze_contrast_score(scene, method=method)
    s_hazy = compute_haze_contrast_score(add_atmospheric_haze(scene, severity=0.7), method=method)
    assert 0.0 <= s_clean <= 1.0
    assert 0.0 <= s_hazy <= 1.0
    assert s_hazy > s_clean


# ---------------------------------------------------------------------------
# 5. NCHW blob conversion & pipeline integration
# ---------------------------------------------------------------------------


def test_image_to_nchw_blob_rgb_swap_and_normalization() -> None:
    # Pure BGR red pixel -> RGB should be (1.0, 0.0, 0.0)
    img = np.zeros((16, 24, 3), dtype=np.uint8)
    img[:, :] = (0, 0, 255)
    blob = image_to_nchw_blob(img, normalize=True)

    assert blob.shape == (1, 3, 16, 24)
    assert blob.dtype == np.float32
    assert blob.flags["C_CONTIGUOUS"]
    assert float(np.min(blob)) >= 0.0 and float(np.max(blob)) <= 1.0
    assert np.allclose(blob[0, 0], 1.0)
    assert np.allclose(blob[0, 1], 0.0)
    assert np.allclose(blob[0, 2], 0.0)


def test_preprocess_pipeline_bundle() -> None:
    frame = _make_textured_scene(height=720, width=1280)
    cfg = PreprocessConfig(input_size=(640, 640))
    pipe = PreprocessPipeline(cfg)
    res = pipe(frame)

    assert res.blob.shape == (1, 3, 640, 640)
    assert res.blob.dtype == np.float32
    assert res.letterboxed_bgr.shape == (640, 640, 3)
    assert res.enhanced_bgr.shape == frame.shape
    assert res.meta.orig_h == 720 and res.meta.orig_w == 1280

    # Convenience wrapper produces identical result
    res2 = preprocess_frame(frame, config=cfg)
    assert np.array_equal(res.blob, res2.blob)


# ---------------------------------------------------------------------------
# 6. Synthetic degradation generators
# ---------------------------------------------------------------------------


def test_synthetic_haze_blur_noise_behavior_and_determinism() -> None:
    scene = _make_textured_scene()

    # Haze lifts mean intensity toward atmospheric light
    hazy_u = add_atmospheric_haze(scene, severity=0.6, atmospheric_light=(240, 240, 240))
    hazy_g = add_atmospheric_haze(scene, severity=0.6, depth_gradient=True)
    assert float(np.mean(hazy_u)) > float(np.mean(scene))
    # Top row should be hazier (brighter toward 235) than bottom row with depth gradient
    assert float(np.mean(hazy_g[:20])) > float(np.mean(hazy_g[-20:]))

    # Motion blur kernel normalized and reduces Laplacian variance (sharpness)
    k = build_motion_blur_kernel(kernel_size=15, angle_deg=35.0)
    assert k.shape == (15, 15)
    assert float(np.sum(k)) == pytest.approx(1.0, abs=1e-5)
    blurred = add_motion_blur(scene, kernel_size=15, angle_deg=35.0)
    sharp_var = cv2.Laplacian(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    blur_var = cv2.Laplacian(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    assert blur_var < sharp_var

    # Gaussian noise deterministic with seed and empirical std matches target sigma
    flat = np.full((256, 256, 3), 128, dtype=np.uint8)
    n1 = add_gaussian_noise(flat, sigma=18.0, seed=123)
    n2 = add_gaussian_noise(flat, sigma=18.0, seed=123)
    n3 = add_gaussian_noise(flat, sigma=18.0, seed=456)
    assert np.array_equal(n1, n2)
    assert not np.array_equal(n1, n3)
    emp_std = float(np.std(n1.astype(np.float32) - 128.0))
    assert emp_std == pytest.approx(18.0, abs=0.8)

    # Combined pipeline determinism
    d1 = apply_degradation(scene, haze_severity=0.4, blur_kernel=9, blur_angle=20.0, noise_sigma=10.0, seed=7)
    d2 = apply_degradation(scene, haze_severity=0.4, blur_kernel=9, blur_angle=20.0, noise_sigma=10.0, seed=7)
    assert np.array_equal(d1, d2)
