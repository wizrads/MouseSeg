"""Whole-mouse 3D binary Body mask segmentation (`mouse_body_v3.onnx` + Fast 3D Guided Filter + deterministic fallback) and NIfTI saving."""

import gzip
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import onnxruntime as ort
from scipy import ndimage


V3_BODY_GRID_SHAPE = (96, 96, 128)
V3_BODY_HU_WINDOWS = (
    (-1000.0, -100.0),  # Air vs skin edge / low-HU foam & tubes
    (-250.0, 450.0),    # Mouse soft tissue & subcutaneous tumors vs plastic cradles & walls
    (200.0, 1600.0),    # Skeleton vs dense composite / +950 HU support rails
)
DEFAULT_BODY_ONNX = Path(__file__).resolve().parent.parent / "models" / "mouse_body_v3.onnx"
_CONN6 = ndimage.generate_binary_structure(3, 1)
_CACHED_BODY_SESSIONS = {}


def load_body_model(onnx_path=None, num_threads=4):
    """Load `mouse_body_v3.onnx` on CPU, caching by `(resolved_path, num_threads)`. Returns `None` if file is absent."""
    path = Path(onnx_path) if onnx_path is not None else DEFAULT_BODY_ONNX
    if not path.is_file():
        return None
    key = (str(path.resolve()), int(num_threads))
    if key in _CACHED_BODY_SESSIONS:
        return _CACHED_BODY_SESSIONS[key]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(num_threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    _CACHED_BODY_SESSIONS[key] = session
    return session


def lateral_border_values(volume_3d):
    """Return voxels on the four lateral (X, Y) faces of a 3D volume (excluding Z end caps)."""
    return np.concatenate([
        volume_3d[0, :, :].ravel(),
        volume_3d[-1, :, :].ravel(),
        volume_3d[:, 0, :].ravel(),
        volume_3d[:, -1, :].ravel(),
    ])


def is_preclipped_air_hu(hu_volume, border_p10_hu=None, wide_padded=False):
    """Return True when exterior air was pre-clipped around -400 HU instead of -1000 HU."""
    if hu_volume.size == 0:
        return False
    min_val = float(np.min(hu_volume))
    unpadded_clip = (-405.0 <= min_val <= -398.5) and (
        float(np.mean((hu_volume >= -402.5) & (hu_volume <= -398.5))) >= 0.005
    )
    spike_low = -405.0 if wide_padded else -401.0
    padded_spike = (
        float(np.mean((hu_volume >= spike_low) & (hu_volume <= -398.5))) >= 0.010
        and float(np.mean((hu_volume > -980.0) & (hu_volume < -405.0))) < 0.003
    )
    if unpadded_clip or padded_spike:
        return True
    if border_p10_hu is not None and (-415.0 <= float(border_p10_hu) <= -350.0):
        if float(np.percentile(hu_volume, 1.0)) >= -420.0:
            return True
    return False


def fill_2d_slice_holes(mask_3d):
    """Fill enclosed 2D holes inside each axial (X, Y) slice of a 3D boolean mask."""
    inverted = ~mask_3d
    planar_struct = np.zeros((3, 3, 3), dtype=bool)
    planar_struct[1, 1, 1] = True
    planar_struct[0, 1, 1] = planar_struct[2, 1, 1] = True
    planar_struct[1, 0, 1] = planar_struct[1, 2, 1] = True
    labeled, num_features = ndimage.label(inverted, structure=planar_struct)
    if num_features == 0:
        return mask_3d.copy()
    exterior_ids = np.unique(lateral_border_values(labeled))
    return ~(np.isin(labeled, exterior_ids) & inverted)


def fill_3d_holes(mask_3d):
    """Fill enclosed 3D interior cavities (lungs, trachea, GI gas) inside a 3D boolean mask."""
    inverted = ~mask_3d
    labeled, num_features = ndimage.label(inverted, structure=_CONN6)
    if num_features == 0:
        return mask_3d.copy()
    border_ids = np.unique(np.concatenate([
        labeled[0, :, :].ravel(),
        labeled[-1, :, :].ravel(),
        labeled[:, 0, :].ravel(),
        labeled[:, -1, :].ravel(),
        labeled[:, :, 0].ravel(),
        labeled[:, :, -1].ravel(),
    ]))
    return ~(np.isin(labeled, border_ids) & inverted)


def keep_largest_3d_cc(mask_3d):
    """Keep strictly the single largest 6-connected 3D foreground component."""
    labeled, num_cc = ndimage.label(mask_3d, structure=_CONN6)
    if num_cc <= 1:
        return mask_3d.astype(bool, copy=True)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == int(np.argmax(counts))


def _erode6_bool(mask, iters=2):
    cur = mask
    for _ in range(iters):
        out = cur.copy()
        out[1:, :, :] &= cur[:-1, :, :]
        out[:-1, :, :] &= cur[1:, :, :]
        out[:, 1:, :] &= cur[:, :-1, :]
        out[:, :-1, :] &= cur[:, 1:, :]
        out[:, :, 1:] &= cur[:, :, :-1]
        out[:, :, :-1] &= cur[:, :, 1:]
        cur = out
    return cur


def _dilate6_bool(mask, iters=2):
    cur = mask
    for _ in range(iters):
        out = cur.copy()
        out[1:, :, :] |= cur[:-1, :, :]
        out[:-1, :, :] |= cur[1:, :, :]
        out[:, 1:, :] |= cur[:, :-1, :]
        out[:, :-1, :] |= cur[:, 1:, :]
        out[:, :, 1:] |= cur[:, :, :-1]
        out[:, :, :-1] |= cur[:, :, 1:]
        cur = out
    return cur


def _box_downsample_weights_1d(in_len, out_len):
    scale = float(in_len) / float(max(out_len, 1))
    u = np.arange(out_len, dtype=np.float64)
    lo = u * scale
    hi = (u + 1.0) * scale
    width = np.maximum(hi - lo, 1e-6)
    j = np.arange(in_len, dtype=np.float64)[None, :]
    ov = np.maximum(0.0, np.minimum(hi[:, None], j + 1.0) - np.maximum(lo[:, None], j))
    w = (ov / width[:, None]).astype(np.float32)
    return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-6)


def _resample_box_3d(vol_3d, out_shape):
    cur = np.asarray(vol_3d, dtype=np.float32)
    cur_dims = [cur.shape[0], cur.shape[1], cur.shape[2]]
    weights = [_box_downsample_weights_1d(cur.shape[i], int(out_shape[i])) for i in range(3)]
    for axis in sorted(range(3), key=lambda a: cur_dims[a] / max(int(out_shape[a]), 1), reverse=True):
        out_len = int(out_shape[axis])
        if cur.shape[axis] == out_len:
            continue
        w = weights[axis]
        if axis == 0:
            cur = (w @ cur.reshape(cur.shape[0], -1)).reshape(out_len, cur.shape[1], cur.shape[2])
        elif axis == 1:
            cur = np.matmul(w, cur)
        else:
            cur = (cur.reshape(-1, cur.shape[2]) @ np.ascontiguousarray(w.T)).reshape(cur.shape[0], cur.shape[1], out_len)
        cur_dims[axis] = out_len
    return cur


def _linear_upsample_weights_1d(in_len, out_len):
    pos = np.clip(
        (np.arange(out_len, dtype=np.float64) + 0.5) * (in_len / float(max(out_len, 1))) - 0.5,
        0.0,
        max(0.0, in_len - 1.0),
    )
    i0 = np.minimum(np.floor(pos).astype(np.int32), max(0, in_len - 1))
    i1 = np.minimum(i0 + 1, max(0, in_len - 1))
    frac = (pos - i0).astype(np.float32)
    w = np.zeros((out_len, in_len), dtype=np.float32)
    rows = np.arange(out_len)
    w[rows, i0] += np.float32(1.0) - frac
    w[rows, i1] += frac
    return w


def _find_active_non_air_bbox(hu_3d, sp_mm, thresh_hu=-750.0, pad_mm=2.0):
    strides = [max(1, hu_3d.shape[i] // 160, int(round(0.50 / max(sp_mm[i], 1e-4)))) for i in range(3)]
    sub = hu_3d[::strides[0], ::strides[1], ::strides[2]]
    fg = sub > thresh_hu
    if not np.any(fg):
        return (0, hu_3d.shape[0], 0, hu_3d.shape[1], 0, hu_3d.shape[2])
    coords = np.nonzero(fg)
    bounds = []
    for i in range(3):
        pad_vox = int(math.ceil(pad_mm / max(sp_mm[i], 1e-4)))
        lo = max(0, int(coords[i].min()) * strides[i] - pad_vox)
        hi = min(hu_3d.shape[i], (int(coords[i].max()) + 1) * strides[i] + pad_vox)
        bounds.append((lo, hi))
    return (bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1], bounds[2][0], bounds[2][1])


def _is_preclipped_air_v3(hu_view, sp_mm):
    strides = [max(1, hu_view.shape[i] // 128, int(round(0.50 / max(sp_mm[i], 1e-4)))) for i in range(3)]
    sub = hu_view[::strides[0], ::strides[1], ::strides[2]]
    if sub.size == 0:
        return False
    b_p10 = float(np.percentile(lateral_border_values(sub), 10.0))
    near_400 = float(np.mean((sub >= -415.0) & (sub <= -395.0)))
    low_air = float(np.mean((sub > -980.0) & (sub < -420.0)))
    return (
        (-415.0 <= b_p10 <= -350.0 and float(np.percentile(sub, 1.0)) >= -420.0)
        or (near_400 >= 0.015 and low_air < 0.005)
    )


def _scale_hu_to_v3_channels(hu_grid):
    if not np.isfinite(hu_grid).all():
        raise ValueError("NaN or Inf encountered in body network HU grid")
    chans = []
    for lo, hi in V3_BODY_HU_WINDOWS:
        inv = np.float32(1.0 / (hi - lo))
        ch = (np.clip(hu_grid, np.float32(lo), np.float32(hi)) - np.float32(lo)) * inv
        chans.append(np.ascontiguousarray(ch, dtype=np.float32))
    return np.stack(chans, axis=0)


def _fast_guided_filter_coeffs_3d_2ch(guide_soft_grid, guide_high_grid, prob_grid, radius=1, eps=2.5e-3):
    """He & Sun (2015) O(N) 3D 2-Channel Guided Filter coefficients `(ma0, ma1, mb)` on the compact 96-grid foreground box."""
    win = (1, 2 * int(radius) + 1, 2 * int(radius) + 1, 2 * int(radius) + 1)
    s8 = np.stack([
        guide_soft_grid,
        guide_high_grid,
        prob_grid,
        guide_soft_grid * guide_soft_grid,
        guide_high_grid * guide_high_grid,
        guide_soft_grid * guide_high_grid,
        guide_soft_grid * prob_grid,
        guide_high_grid * prob_grid,
    ], axis=0)
    m8 = ndimage.uniform_filter(s8, size=win, mode="nearest")
    m0, m1, mp = m8[0], m8[1], m8[2]
    v00 = np.maximum(m8[3] - m0 * m0, np.float32(0.0)) + np.float32(eps)
    v11 = np.maximum(m8[4] - m1 * m1, np.float32(0.0)) + np.float32(eps)
    v01 = m8[5] - m0 * m1
    c0p = m8[6] - m0 * mp
    c1p = m8[7] - m1 * mp

    inv_det = np.float32(1.0) / np.maximum(v00 * v11 - v01 * v01, np.float32(eps * eps))
    a0 = (v11 * c0p - v01 * c1p) * inv_det
    a1 = (v00 * c1p - v01 * c0p) * inv_det
    b = mp - a0 * m0 - a1 * m1

    m3 = ndimage.uniform_filter(np.stack([a0, a1, b], axis=0), size=win, mode="nearest")
    return m3[0], m3[1], m3[2]


def _preprocess_ct_for_body_v3(raw_ras, sp_mm, slope=1.0, inter=0.0):
    """Active-FOV crop, pre-clipped air harmonization, odd-center striding (<0.11 mm), and 96x96x128 resampling."""
    if raw_ras.ndim != 3:
        raise ValueError(f"Expected 3D CT volume, got shape {raw_ras.shape}")
    eff_slope = float(slope) if (slope is not None and math.isfinite(slope) and float(slope) != 0.0) else 1.0
    eff_inter = float(inter) if (inter is not None and math.isfinite(inter)) else 0.0

    # Odd integer stride (3 for 0.06..0.11 mm, 5 for <0.06 mm): center voxel st*k + st//2 has zero phase shift
    pre_strides = tuple(5 if s < 0.06 else (3 if s < 0.11 else 1) for s in sp_mm)
    if pre_strides != (1, 1, 1):
        offs = tuple(st // 2 for st in pre_strides)
        n_trim = tuple((raw_ras.shape[i] // pre_strides[i]) * pre_strides[i] for i in range(3))
        coarse_raw = raw_ras[offs[0] : n_trim[0] : pre_strides[0], offs[1] : n_trim[1] : pre_strides[1], offs[2] : n_trim[2] : pre_strides[2]]
        coarse_view = np.asarray(coarse_raw, dtype=np.float32) * np.float32(eff_slope) + np.float32(eff_inter)
    elif raw_ras.dtype == np.float32 and eff_slope == 1.0 and eff_inter == 0.0:
        coarse_view = raw_ras
    else:
        coarse_view = np.asarray(raw_ras, dtype=np.float32) * np.float32(eff_slope) + np.float32(eff_inter)

    if not np.isfinite(coarse_view).all():
        raise ValueError("Non-finite HU values in input CT")
    sub_sp = tuple(float(sp_mm[i]) * pre_strides[i] for i in range(3))

    did_harm = _is_preclipped_air_v3(coarse_view, sub_sp)
    if did_harm:
        sub_work = np.array(coarse_view, dtype=np.float32, copy=True)
        sub_work[(sub_work >= -415.0) & (sub_work <= -395.0)] = np.float32(-1000.0)
        sx0, sx1, sy0, sy1, sz0, sz1 = _find_active_non_air_bbox(sub_work, sub_sp)
        fine_crop_hu = sub_work[sx0:sx1, sy0:sy1, sz0:sz1]
    else:
        sx0, sx1, sy0, sy1, sz0, sz1 = _find_active_non_air_bbox(coarse_view, sub_sp)
        fine_crop_hu = (
            np.ascontiguousarray(coarse_view[sx0:sx1, sy0:sy1, sz0:sz1], dtype=np.float32)
            if pre_strides != (1, 1, 1)
            else coarse_view[sx0:sx1, sy0:sy1, sz0:sz1]
        )

    bbox = (
        sx0 * pre_strides[0], min(raw_ras.shape[0], sx1 * pre_strides[0]),
        sy0 * pre_strides[1], min(raw_ras.shape[1], sy1 * pre_strides[1]),
        sz0 * pre_strides[2], min(raw_ras.shape[2], sz1 * pre_strides[2]),
    )
    hu_grid = _resample_box_3d(fine_crop_hu, V3_BODY_GRID_SHAPE)
    return _scale_hu_to_v3_channels(hu_grid), hu_grid, fine_crop_hu, pre_strides, bbox


def _binomial_xy_inplace(vol, b1, b2):
    """Zero-allocation 1-pass separable 2D (X, Y) [0.25, 0.5, 0.25] binomial smoothing (`mode='nearest'`) into `b2`."""
    if vol.shape[0] > 2:
        np.add(vol[:-2], vol[2:], out=b1[1:-1])
        np.add(vol[0], vol[1], out=b1[0])
        np.add(vol[-2], vol[-1], out=b1[-1])
        b1 += vol
        b1 += vol
        b1 *= np.float32(0.25)
    elif vol.shape[0] == 2:
        b1[0] = np.float32(0.75) * vol[0] + np.float32(0.25) * vol[1]
        b1[1] = np.float32(0.25) * vol[0] + np.float32(0.75) * vol[1]
    else:
        np.copyto(b1, vol)

    if vol.shape[1] > 2:
        np.add(b1[:, :-2], b1[:, 2:], out=b2[:, 1:-1])
        np.add(b1[:, 0], b1[:, 1], out=b2[:, 0])
        np.add(b1[:, -2], b1[:, -1], out=b2[:, -1])
        b2 += b1
        b2 += b1
        b2 *= np.float32(0.25)
    elif vol.shape[1] == 2:
        b2[:, 0] = np.float32(0.75) * b1[:, 0] + np.float32(0.25) * b1[:, 1]
        b2[:, 1] = np.float32(0.25) * b1[:, 0] + np.float32(0.75) * b1[:, 1]
    else:
        np.copyto(b2, b1)
    return b2


def _fast_keep_largest_3d_cc_inplace(mask):
    ax_x = np.flatnonzero(mask.any(axis=(1, 2)))
    if ax_x.size == 0:
        return
    ax_y = np.flatnonzero(mask.any(axis=(0, 2)))
    ax_z = np.flatnonzero(mask.any(axis=(0, 1)))
    x0, x1 = int(ax_x[0]), int(ax_x[-1]) + 1
    y0, y1 = int(ax_y[0]), int(ax_y[-1]) + 1
    z0, z1 = int(ax_z[0]), int(ax_z[-1]) + 1
    mask[x0:x1, y0:y1, z0:z1] = keep_largest_3d_cc(mask[x0:x1, y0:y1, z0:z1])


def _upsample_subbox_strided_to_native(sub_f32, sub_box, fine_shape, target_shape, thresh=0.425):
    ux0_f, ux1_f, uy0_f, uy1_f, uz0_f, uz1_f = sub_box
    fx0, fx1 = max(0, ux0_f - 1), min(fine_shape[0], ux1_f + 1)
    fy0, fy1 = max(0, uy0_f - 1), min(fine_shape[1], uy1_f + 1)
    fz0, fz1 = max(0, uz0_f - 1), min(fine_shape[2], uz1_f + 1)

    pad_sub = np.zeros((fx1 - fx0, fy1 - fy0, fz1 - fz0), dtype=np.float32)
    pad_sub[ux0_f - fx0 : ux1_f - fx0, uy0_f - fy0 : uy1_f - fy0, uz0_f - fz0 : uz1_f - fz0] = sub_f32

    tx, ty, tz = target_shape
    wx_f = _linear_upsample_weights_1d(fine_shape[0], tx)[:, fx0:fx1]
    wy_f = _linear_upsample_weights_1d(fine_shape[1], ty)[:, fy0:fy1]
    wz_f = _linear_upsample_weights_1d(fine_shape[2], tz)[:, fz0:fz1]
    ax, ay, az = np.flatnonzero(wx_f.sum(1) > 1e-5), np.flatnonzero(wy_f.sum(1) > 1e-5), np.flatnonzero(wz_f.sum(1) > 1e-5)
    if ax.size == 0 or ay.size == 0 or az.size == 0:
        return np.zeros(target_shape, dtype=bool)

    ux0, ux1 = int(ax[0]), int(ax[-1]) + 1
    uy0, uy1 = int(ay[0]), int(ay[-1]) + 1
    uz0, uz1 = int(az[0]), int(az[-1]) + 1
    wx = np.ascontiguousarray(wx_f[ux0:ux1])
    wy = np.ascontiguousarray(wy_f[uy0:uy1])
    wz_t = np.ascontiguousarray(wz_f[uz0:uz1].T)

    sx_n, sy_n, sz_n = pad_sub.shape
    sub_flat = pad_sub.reshape(-1, sz_n)
    out = np.zeros(target_shape, dtype=bool)
    out_sub = out[ux0:ux1, uy0:uy1, uz0:uz1]
    uz_len = uz1 - uz0
    thr_f = np.float32(thresh)
    for z_s in range(0, uz_len, 96):
        z_e = min(uz_len, z_s + 96)
        bz = z_e - z_s
        cz = (sub_flat @ wz_t[:, z_s:z_e]).reshape(sx_n, sy_n, bz)
        cy = np.matmul(wy, cz)
        out_sub[:, :, z_s:z_e] = (wx @ cy.reshape(sx_n, -1)).reshape(ux1 - ux0, uy1 - uy0, bz) >= thr_f
    return out


def _dilate_xy3_bool(m2d):
    out = m2d.copy()
    out[1:, :] |= m2d[:-1, :]
    out[:-1, :] |= m2d[1:, :]
    tmp = out.copy()
    out[:, 1:] |= tmp[:, :-1]
    out[:, :-1] |= tmp[:, 1:]
    return out


def _dilate_xy3_f32(v3d):
    out = v3d.copy()
    out[1:, :, :] = np.maximum(out[1:, :, :], v3d[:-1, :, :])
    out[:-1, :, :] = np.maximum(out[:-1, :, :], v3d[1:, :, :])
    tmp = out.copy()
    out[:, 1:, :] = np.maximum(out[:, 1:, :], tmp[:, :-1, :])
    out[:, :-1, :] = np.maximum(out[:, :-1, :], tmp[:, 1:, :])
    return out


def _refine_z_extruded_hw_logits_inplace(logits, hu_grid, col_margin=1.7, rod_margin=2.8):
    """Longitudinal Z-bore persistence separating full-bore Z-extruded cradles, tubes, plates, and rails from tumors."""
    l_max = np.max(logits, axis=0, keepdims=True)
    exp_l = np.exp(np.clip(logits - l_max, np.float32(-25.0), np.float32(0.0)))
    p_hw = exp_l[2] / np.sum(exp_l, axis=0)

    raw0 = logits[1] > np.maximum(logits[0], logits[2])
    if np.any(raw0):
        c0 = np.nonzero(raw0)
        bx0, bx1 = max(0, int(c0[0].min()) - 1), min(V3_BODY_GRID_SHAPE[0], int(c0[0].max()) + 2)
        by0, by1 = max(0, int(c0[1].min()) - 1), min(V3_BODY_GRID_SHAPE[1], int(c0[1].max()) + 2)
        bz0, bz1 = max(0, int(c0[2].min()) - 1), min(V3_BODY_GRID_SHAPE[2], int(c0[2].max()) + 2)
        body0_sub = fill_3d_holes(fill_2d_slice_holes(keep_largest_3d_cc(raw0[bx0:bx1, by0:by1, bz0:bz1])))
        deep_interior = np.zeros(V3_BODY_GRID_SHAPE, dtype=bool)
        deep_interior[bx0:bx1, by0:by1, bz0:bz1] = _erode6_bool(body0_sub, iters=4)
        deep_interior &= p_hw < np.float32(0.05)
    else:
        deep_interior = np.zeros(V3_BODY_GRID_SHAPE, dtype=bool)

    conf = p_hw >= np.float32(0.30)
    conf_cnt = np.sum(conf, axis=2, keepdims=True)
    col_frac = conf_cnt * np.float32(1.0 / logits.shape[3])
    col_hu = np.sum(hu_grid * conf, axis=2, keepdims=True) / np.maximum(conf_cnt, np.float32(1.0))
    non_air_z = np.mean(hu_grid > np.float32(-420.0), axis=2, keepdims=True)
    is_col_hw = (
        (~deep_interior)
        & (col_frac >= np.float32(0.16))
        & (non_air_z >= np.float32(0.65))
        & (hu_grid > np.float32(-360.0))
        & (np.abs(hu_grid - col_hu) <= np.float32(115.0))
        & (p_hw >= np.float32(0.014))
    )
    if np.any(is_col_hw):
        logits[2][is_col_hw] = np.maximum(logits[2][is_col_hw], logits[1][is_col_hw] + np.float32(col_margin))

    p_hw_zloc = ndimage.uniform_filter1d(_dilate_xy3_f32(p_hw), size=29, axis=2, mode="nearest")
    rod_cand = (~deep_interior) & (hu_grid > np.float32(520.0)) & (p_hw >= np.float32(0.014)) & (p_hw_zloc >= np.float32(0.06))
    rod_seed = (~deep_interior) & (hu_grid > np.float32(520.0)) & (p_hw >= np.float32(0.35)) & (p_hw_zloc >= np.float32(0.10))
    rod_confirmed = np.zeros(V3_BODY_GRID_SHAPE, dtype=bool)
    if np.any(rod_seed):
        rod_tr = rod_seed.copy()
        nz = logits.shape[3]
        for z in range(1, nz):
            if np.any(rod_tr[:, :, z - 1]):
                rod_tr[:, :, z] |= rod_cand[:, :, z] & _dilate_xy3_bool(rod_tr[:, :, z - 1])
        for z in range(nz - 2, -1, -1):
            if np.any(rod_tr[:, :, z + 1]):
                rod_tr[:, :, z] |= rod_cand[:, :, z] & _dilate_xy3_bool(rod_tr[:, :, z + 1])
        if int(np.count_nonzero(np.any(rod_tr, axis=(0, 1)))) >= int(0.28 * nz):
            logits[2][rod_tr] = np.maximum(logits[2][rod_tr], logits[1][rod_tr] + np.float32(rod_margin))
            rod_confirmed = _dilate6_bool(rod_tr, iters=1)
    return rod_confirmed


def predict_body_mask_v3_onnx(
    session,
    raw_ras,
    sp_mm,
    slope=1.0,
    inter=0.0,
    guided_radius=1,
    guided_eps=2.5e-3,
    prob_thresh=0.425,
    return_hw_info=False,
):
    """Run `mouse_body_v3.onnx` + 2-Channel Fast 3D Guided Filter + 3D binomial smoothing to produce a single-CC Body mask."""
    thr_f = np.float32(prob_thresh)
    thr_hw_f = np.float32(max(prob_thresh, 0.545))

    x_3ch, hu_grid, fine_crop_hu, pre_strides, (x0, x1, y0, y1, z0, z1) = _preprocess_ct_for_body_v3(
        raw_ras, sp_mm, slope=slope, inter=inter
    )
    in_name = session.get_inputs()[0].name
    logits = np.array(session.run(None, {in_name: x_3ch[None]})[0][0], dtype=np.float32, copy=True)
    if logits.shape != (3, *V3_BODY_GRID_SHAPE) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid mouse_body_v3 logits shape: {logits.shape}")
    rod_96 = _refine_z_extruded_hw_logits_inplace(logits, hu_grid)
    hw_info = (rod_96, (x0, x1, y0, y1, z0, z1)) if return_hw_info else None

    raw_96 = logits[1] > np.maximum(logits[0], logits[2])
    if not np.any(raw_96):
        empty = np.zeros(raw_ras.shape, dtype=bool)
        return (empty, hw_info) if return_hw_info else empty
    rc = np.nonzero(raw_96)
    rx0, rx1 = max(0, int(rc[0].min()) - 1), min(V3_BODY_GRID_SHAPE[0], int(rc[0].max()) + 2)
    ry0, ry1 = max(0, int(rc[1].min()) - 1), min(V3_BODY_GRID_SHAPE[1], int(rc[1].max()) + 2)
    rz0, rz1 = max(0, int(rc[2].min()) - 1), min(V3_BODY_GRID_SHAPE[2], int(rc[2].max()) + 2)
    sub_clean = fill_3d_holes(fill_2d_slice_holes(keep_largest_3d_cc(raw_96[rx0:rx1, ry0:ry1, rz0:rz1])))

    gx0, gx1 = max(0, rx0 - 2), min(V3_BODY_GRID_SHAPE[0], rx1 + 2)
    gy0, gy1 = max(0, ry0 - 2), min(V3_BODY_GRID_SHAPE[1], ry1 + 2)
    gz0, gz1 = max(0, rz0 - 2), min(V3_BODY_GRID_SHAPE[2], rz1 + 2)
    mask_s = np.zeros((gx1 - gx0, gy1 - gy0, gz1 - gz0), dtype=bool)
    mask_s[rx0 - gx0 : rx1 - gx0, ry0 - gy0 : ry1 - gy0, rz0 - gz0 : rz1 - gz0] = sub_clean
    core_s = _erode6_bool(mask_s, iters=2)
    valid_s = _dilate6_bool(mask_s, iters=2)

    lg_s = logits[:, gx0:gx1, gy0:gy1, gz0:gz1]
    l_max = np.max(lg_s, axis=0, keepdims=True)
    exp_l = np.exp(np.clip(lg_s - l_max, np.float32(-25.0), np.float32(0.0)))
    pr_s = exp_l / np.sum(exp_l, axis=0, keepdims=True)
    p_air_s, p_mouse_s, p_hw_s = pr_s[0], pr_s[1], pr_s[2]

    score_s = np.clip(np.float32(0.5) + np.float32(0.5) * (p_mouse_s - np.maximum(p_air_s, p_hw_s)), np.float32(0.0), np.float32(1.0))
    score_s = np.where(core_s, np.float32(1.0), np.where(mask_s, np.maximum(score_s, np.float32(0.75)), np.where(valid_s, score_s, np.float32(0.0))))

    fine_shape = fine_crop_hu.shape
    fx_n, fy_n, fz_n = fine_shape
    wx_f = _linear_upsample_weights_1d(V3_BODY_GRID_SHAPE[0], fx_n)[:, gx0:gx1]
    wy_f = _linear_upsample_weights_1d(V3_BODY_GRID_SHAPE[1], fy_n)[:, gy0:gy1]
    wz_f = _linear_upsample_weights_1d(V3_BODY_GRID_SHAPE[2], fz_n)[:, gz0:gz1]
    ax, ay, az = np.flatnonzero(wx_f.sum(1) > 1e-5), np.flatnonzero(wy_f.sum(1) > 1e-5), np.flatnonzero(wz_f.sum(1) > 1e-5)
    if ax.size == 0 or ay.size == 0 or az.size == 0:
        empty = np.zeros(raw_ras.shape, dtype=bool)
        return (empty, hw_info) if return_hw_info else empty

    ux0, ux1 = int(ax[0]), int(ax[-1]) + 1
    uy0, uy1 = int(ay[0]), int(ay[-1]) + 1
    uz0, uz1 = int(az[0]), int(az[-1]) + 1
    wx = np.ascontiguousarray(wx_f[ux0:ux1])
    wy = np.ascontiguousarray(wy_f[uy0:uy1])
    wz_t = np.ascontiguousarray(wz_f[uz0:uz1].T)
    nx_u, ny_u, uz_len = ux1 - ux0, uy1 - uy0, uz1 - uz0
    sx_n, sy_n, sz_n = score_s.shape

    hu_sub96 = hu_grid[gx0:gx1, gy0:gy1, gz0:gz1]
    gs_96 = np.clip((hu_sub96 + np.float32(900.0)) * np.float32(1.0 / 900.0), np.float32(0.0), np.float32(1.0))
    gh_96 = np.clip((hu_sub96 + np.float32(50.0)) * np.float32(1.0 / 1050.0), np.float32(0.0), np.float32(1.0))
    ma0_s, ma1_s, mb_s = _fast_guided_filter_coeffs_3d_2ch(gs_96, gh_96, score_s, radius=guided_radius, eps=guided_eps)

    pack3_flat = np.stack([ma0_s, ma1_s, mb_s], axis=0).reshape(3 * sx_n * sy_n, sz_n)
    icx = np.clip((np.arange(ux0, ux1) * V3_BODY_GRID_SHAPE[0]) // max(fx_n, 1) - gx0, 0, sx_n - 1)
    icy = np.clip((np.arange(uy0, uy1) * V3_BODY_GRID_SHAPE[1]) // max(fy_n, 1) - gy0, 0, sy_n - 1)
    icz = np.clip((np.arange(uz0, uz1) * V3_BODY_GRID_SHAPE[2]) // max(fz_n, 1) - gz0, 0, sz_n - 1)
    core_xy = core_s[icx[:, None], icy[None, :], :]
    hw_contact_s = _dilate6_bool(p_hw_s >= np.float32(0.14), iters=1) | (p_hw_s >= np.float32(0.10))
    hw_contact_xy = hw_contact_s[icx[:, None], icy[None, :], :]
    hw_veto_s = p_hw_s >= np.float32(0.15)
    hu_f_sub = fine_crop_hu[ux0:ux1, uy0:uy1, uz0:uz1]

    keep_soft_for_strided = pre_strides != (1, 1, 1)
    soft_sub = np.empty((nx_u, ny_u, uz_len), dtype=np.float32) if keep_soft_for_strided else None
    mf_sub = None if keep_soft_for_strided else np.empty((nx_u, ny_u, uz_len), dtype=bool)

    blk = min(64, uz_len)
    q_buf = np.empty((nx_u, ny_u, blk), dtype=np.float32)
    g_buf = np.empty((nx_u, ny_u, blk), dtype=np.float32)
    u_buf = np.empty((nx_u, ny_u, blk), dtype=np.float32)
    prev_z2 = np.empty((nx_u, ny_u), dtype=np.float32)
    prev_z1 = np.empty((nx_u, ny_u), dtype=np.float32)
    prev_lock_last = None
    prev_hwc_last = None
    hw_shift = thr_hw_f - thr_f

    for z_s in range(0, uz_len, 64):
        z_e = min(uz_len, z_s + 64)
        bz = z_e - z_s
        q_sl = q_buf[:, :, :bz]
        g_sl = g_buf[:, :, :bz]
        u_sl = u_buf[:, :, :bz]

        cz = (pack3_flat @ wz_t[:, z_s:z_e]).reshape(3 * sx_n, sy_n, bz)
        cy = np.matmul(wy, cz).reshape(3, sx_n, ny_u * bz)
        hu_sl = np.asarray(hu_f_sub[:, :, z_s:z_e], dtype=np.float32)

        np.matmul(wx, cy[2], out=q_sl.reshape(nx_u, ny_u * bz))

        np.add(hu_sl, np.float32(900.0), out=g_sl)
        np.multiply(g_sl, np.float32(1.0 / 900.0), out=g_sl)
        np.clip(g_sl, np.float32(0.0), np.float32(1.0), out=g_sl)
        np.matmul(wx, cy[0], out=u_sl.reshape(nx_u, ny_u * bz))
        g_sl *= u_sl
        q_sl += g_sl

        np.add(hu_sl, np.float32(50.0), out=g_sl)
        np.multiply(g_sl, np.float32(1.0 / 1050.0), out=g_sl)
        np.clip(g_sl, np.float32(0.0), np.float32(1.0), out=g_sl)
        np.matmul(wx, cy[1], out=u_sl.reshape(nx_u, ny_u * bz))
        g_sl *= u_sl
        q_sl += g_sl

        core_sl = core_xy[:, :, icz[z_s:z_e]]
        np.clip(q_sl, np.float32(0.0), np.float32(1.0), out=q_sl)
        np.add(hu_sl, np.float32(800.0), out=g_sl)
        np.multiply(g_sl, np.float32(1.0 / 220.0), out=g_sl)
        np.clip(g_sl, np.float32(0.0), np.float32(1.0), out=g_sl)
        q_sl *= g_sl
        hi_x, hi_y, hi_z = np.nonzero((hu_sl > np.float32(520.0)) & (~core_sl) & (q_sl >= np.float32(0.25)))
        if hi_x.size > 0:
            veto = hw_veto_s[icx[hi_x], icy[hi_y], icz[z_s + hi_z]]
            if np.any(veto):
                q_sl[hi_x[veto], hi_y[veto], hi_z[veto]] = np.float32(0.0)
        hwc_sl = hw_contact_xy[:, :, icz[z_s:z_e]]
        lock_sl = core_sl | ((~hwc_sl) & (q_sl >= np.float32(0.72)) & (hu_sl > np.float32(-250.0)))
        np.maximum(q_sl, core_sl, out=q_sl)

        xy = _binomial_xy_inplace(q_sl, g_sl, u_sl)
        if z_s > 0:
            p_prev = np.float32(0.25) * (prev_z2 + xy[:, :, 0]) + np.float32(0.50) * prev_z1
            if hw_shift > 0:
                p_prev[prev_hwc_last] = np.maximum(p_prev[prev_hwc_last] - hw_shift, np.float32(0.0))
            if keep_soft_for_strided:
                soft_sub[:, :, z_s - 1] = np.maximum(p_prev, prev_lock_last)
            else:
                mf_sub[:, :, z_s - 1] = prev_lock_last | (p_prev >= thr_f)

        if bz == 1:
            if z_s == 0 and z_e == uz_len:
                sl0 = xy[:, :, 0].copy()
                if hw_shift > 0:
                    sl0[hwc_sl[:, :, 0]] = np.maximum(sl0[hwc_sl[:, :, 0]] - hw_shift, np.float32(0.0))
                if keep_soft_for_strided:
                    soft_sub[:, :, 0] = np.maximum(sl0, lock_sl[:, :, 0])
                else:
                    mf_sub[:, :, 0] = lock_sl[:, :, 0] | (sl0 >= thr_f)
            else:
                if z_s > 0:
                    np.copyto(prev_z2, prev_z1)
                else:
                    np.copyto(prev_z2, xy[:, :, 0])
                np.copyto(prev_z1, xy[:, :, 0])
                prev_lock_last = lock_sl[:, :, 0]
                prev_hwc_last = hwc_sl[:, :, 0]
                if z_e == uz_len:
                    p_end = np.float32(0.25) * prev_z2 + np.float32(0.75) * prev_z1
                    if hw_shift > 0:
                        p_end[prev_hwc_last] = np.maximum(p_end[prev_hwc_last] - hw_shift, np.float32(0.0))
                    if keep_soft_for_strided:
                        soft_sub[:, :, z_e - 1] = np.maximum(p_end, prev_lock_last)
                    else:
                        mf_sub[:, :, z_e - 1] = prev_lock_last | (p_end >= thr_f)
        else:
            if z_s == 0:
                p0 = np.float32(0.75) * xy[:, :, 0] + np.float32(0.25) * xy[:, :, 1]
            else:
                p0 = np.float32(0.25) * (prev_z1 + xy[:, :, 1]) + np.float32(0.50) * xy[:, :, 0]
            if hw_shift > 0:
                p0[hwc_sl[:, :, 0]] = np.maximum(p0[hwc_sl[:, :, 0]] - hw_shift, np.float32(0.0))
            if keep_soft_for_strided:
                soft_sub[:, :, z_s] = np.maximum(p0, lock_sl[:, :, 0])
            else:
                mf_sub[:, :, z_s] = lock_sl[:, :, 0] | (p0 >= thr_f)

            if bz > 2:
                q_mid = q_sl[:, :, 1 : bz - 1]
                np.add(xy[:, :, :-2], xy[:, :, 2:], out=q_mid)
                q_mid += xy[:, :, 1:-1]
                q_mid += xy[:, :, 1:-1]
                q_mid *= np.float32(0.25)
                if hw_shift > 0:
                    hw_mid = hwc_sl[:, :, 1 : bz - 1]
                    q_mid[hw_mid] = np.maximum(q_mid[hw_mid] - hw_shift, np.float32(0.0))
                if keep_soft_for_strided:
                    np.maximum(q_mid, lock_sl[:, :, 1 : bz - 1], out=soft_sub[:, :, z_s + 1 : z_e - 1])
                else:
                    mf_sub[:, :, z_s + 1 : z_e - 1] = lock_sl[:, :, 1 : bz - 1] | (q_mid >= thr_f)

            if z_e == uz_len:
                p_last = np.float32(0.25) * xy[:, :, -2] + np.float32(0.75) * xy[:, :, -1]
                if hw_shift > 0:
                    p_last[hwc_sl[:, :, -1]] = np.maximum(p_last[hwc_sl[:, :, -1]] - hw_shift, np.float32(0.0))
                if keep_soft_for_strided:
                    soft_sub[:, :, z_e - 1] = np.maximum(p_last, lock_sl[:, :, -1])
                else:
                    mf_sub[:, :, z_e - 1] = lock_sl[:, :, -1] | (p_last >= thr_f)
            else:
                np.copyto(prev_z2, xy[:, :, -2])
                np.copyto(prev_z1, xy[:, :, -1])
                prev_lock_last = lock_sl[:, :, -1]
                prev_hwc_last = hwc_sl[:, :, -1]

    out_mask = np.zeros(raw_ras.shape, dtype=bool)
    sub_box = (ux0, ux1, uy0, uy1, uz0, uz1)
    if pre_strides == (1, 1, 1):
        _fast_keep_largest_3d_cc_inplace(mf_sub)
        out_mask[x0 + ux0 : x0 + ux1, y0 + uy0 : y0 + uy1, z0 + uz0 : z0 + uz1] = mf_sub
        return (out_mask, hw_info) if return_hw_info else out_mask

    fc = keep_largest_3d_cc(soft_sub >= thr_f)
    fc_d1 = _dilate6_bool(fc, iters=1)
    src_sub = np.where(
        fc,
        np.maximum(soft_sub, np.float32(prob_thresh + 1e-3)),
        np.where(fc_d1, np.minimum(soft_sub, np.float32(prob_thresh - 1e-3)), np.float32(0.0)),
    )
    out_mask[x0:x1, y0:y1, z0:z1] = _upsample_subbox_strided_to_native(
        src_sub, sub_box, fine_shape, (x1 - x0, y1 - y0, z1 - z0), thresh=prob_thresh
    )
    return (out_mask, hw_info) if return_hw_info else out_mask


def predict_body_coarse_96_only(session, raw_ras, sp_mm, slope=1.0, inter=0.0):
    """Run `mouse_body_v3.onnx` on `96x96x128` only (~44 ms), skipping native-grid guided filtering when `--body-mask` is off."""
    x_3ch, hu_grid, _, _, bbox = _preprocess_ct_for_body_v3(raw_ras, sp_mm, slope=slope, inter=inter)
    in_name = session.get_inputs()[0].name
    logits = np.array(session.run(None, {in_name: x_3ch[None]})[0][0], dtype=np.float32, copy=True)
    if logits.shape != (3, *V3_BODY_GRID_SHAPE) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid mouse_body_v3 logits shape: {logits.shape}")
    rod_96 = _refine_z_extruded_hw_logits_inplace(logits, hu_grid)
    raw_96 = logits[1] > np.maximum(logits[0], logits[2])
    if not np.any(raw_96):
        return np.zeros(V3_BODY_GRID_SHAPE, dtype=bool), rod_96, bbox
    rc = np.nonzero(raw_96)
    rx0, rx1 = max(0, int(rc[0].min()) - 1), min(V3_BODY_GRID_SHAPE[0], int(rc[0].max()) + 2)
    ry0, ry1 = max(0, int(rc[1].min()) - 1), min(V3_BODY_GRID_SHAPE[1], int(rc[1].max()) + 2)
    rz0, rz1 = max(0, int(rc[2].min()) - 1), min(V3_BODY_GRID_SHAPE[2], int(rc[2].max()) + 2)
    body_96 = np.zeros(V3_BODY_GRID_SHAPE, dtype=bool)
    body_96[rx0:rx1, ry0:ry1, rz0:rz1] = fill_3d_holes(fill_2d_slice_holes(keep_largest_3d_cc(raw_96[rx0:rx1, ry0:ry1, rz0:rz1])))
    return body_96, rod_96, bbox


def fast_apply_native_body_filter_v3(
    full_ras_seg,
    full_ras_body,
    body_hw_info,
    crop_bounds,
    tumor_id=12,
    max_grow_iters=24,
):
    """Sparse O(|exterior|) native body filter (~20 ms vs 2,380 ms full-volume morphology, -49% Peak RAM)."""
    x0, x1, y0, y1, z0, z1 = crop_bounds
    seg_crop = full_ras_seg[x0:x1, y0:y1, z0:z1]
    body_crop = full_ras_body[x0:x1, y0:y1, z0:z1]
    cx, cy, cz = seg_crop.shape

    # Collect sparse exterior coordinates `(seg_crop > 0) & (~body_crop)` in cache-friendly C-contiguous X slabs
    ex_chunks, ey_chunks, ez_chunks = [], [], []
    for xs in range(0, cx, 64):
        xe = min(cx, xs + 64)
        s_sl = seg_crop[xs:xe]
        if not np.any(s_sl):
            continue
        lx, ly, lz = np.nonzero((s_sl > 0) & (~body_crop[xs:xe]))
        if lx.size > 0:
            ex_chunks.append(lx + xs)
            ey_chunks.append(ly)
            ez_chunks.append(lz)
    if not ex_chunks:
        return

    ex = np.concatenate(ex_chunks) if len(ex_chunks) > 1 else ex_chunks[0]
    ey = np.concatenate(ey_chunks) if len(ey_chunks) > 1 else ey_chunks[0]
    ez = np.concatenate(ez_chunks) if len(ez_chunks) > 1 else ez_chunks[0]
    del ex_chunks, ey_chunks, ez_chunks
    elbl = seg_crop[ex, ey, ez]

    # 1. Zero external Bone (10) inside Z-extruded hardware rails (`rod_96`) or outside active body bbox
    is_bone = elbl == 10
    if np.any(is_bone) and body_hw_info is not None:
        hw_96, (bx0, bx1, by0, by1, bz0, bz1) = body_hw_info
        bx_i, by_i, bz_i = ex[is_bone], ey[is_bone], ez[is_bone]
        gx, gy, gz = x0 + bx_i, y0 + by_i, z0 + bz_i
        in_box = (gx >= bx0) & (gx < bx1) & (gy >= by0) & (gy < by1) & (gz >= bz0) & (gz < bz1)
        drop_b = ~in_box
        if np.any(in_box):
            ix96 = np.clip(((gx[in_box] - bx0) * hw_96.shape[0]) // max(bx1 - bx0, 1), 0, hw_96.shape[0] - 1)
            iy96 = np.clip(((gy[in_box] - by0) * hw_96.shape[1]) // max(by1 - by0, 1), 0, hw_96.shape[1] - 1)
            iz96 = np.clip(((gz[in_box] - bz0) * hw_96.shape[2]) // max(bz1 - bz0, 1), 0, hw_96.shape[2] - 1)
            drop_b[in_box] = hw_96[ix96, iy96, iz96]
        if np.any(drop_b):
            seg_crop[bx_i[drop_b], by_i[drop_b], bz_i[drop_b]] = 0

    # 2. Zero external soft organs (1..9) not 6-adjacent to `body_crop`
    is_soft = (elbl >= 1) & (elbl <= 9)
    if np.any(is_soft):
        sx, sy, sz = ex[is_soft], ey[is_soft], ez[is_soft]
        touches_body = (
            body_crop[np.maximum(sx - 1, 0), sy, sz]
            | body_crop[np.minimum(sx + 1, cx - 1), sy, sz]
            | body_crop[sx, np.maximum(sy - 1, 0), sz]
            | body_crop[sx, np.minimum(sy + 1, cy - 1), sz]
            | body_crop[sx, sy, np.maximum(sz - 1, 0)]
            | body_crop[sx, sy, np.minimum(sz + 1, cz - 1)]
        )
        drop_s = ~touches_body
        if np.any(drop_s):
            seg_crop[sx[drop_s], sy[drop_s], sz[drop_s]] = 0

    # 3. External tumor components must touch `body_d1` (evaluated strictly inside tight tumor bbox)
    is_tum = elbl == tumor_id
    if np.any(is_tum):
        tum_crop = seg_crop == tumor_id
        tx_i, ty_i, tz_i = np.nonzero(tum_crop)
        if tx_i.size > 0:
            tx0, tx1 = max(0, int(tx_i.min()) - 1), min(cx, int(tx_i.max()) + 2)
            ty0, ty1 = max(0, int(ty_i.min()) - 1), min(cy, int(ty_i.max()) + 2)
            tz0, tz1 = max(0, int(tz_i.min()) - 1), min(cz, int(tz_i.max()) + 2)
            t_sub = tum_crop[tx0:tx1, ty0:ty1, tz0:tz1]
            b_sub_d1 = _dilate6_bool(body_crop[tx0:tx1, ty0:ty1, tz0:tz1], iters=1)
            lbl_t, n_t = ndimage.label(t_sub, structure=_CONN6)
            if n_t > 0:
                valid_t = np.unique(lbl_t[b_sub_d1 & (lbl_t > 0)])
                drop_t = (lbl_t > 0) & (~np.isin(lbl_t, valid_t))
                if np.any(drop_t):
                    seg_crop[tx0:tx1, ty0:ty1, tz0:tz1][drop_t] = 0

    # 4. Sparse 6-connected frontier attachment (plus symmetric 1-voxel corner bridge for diagonal incisor/toe bone tips)
    surv = seg_crop[ex, ey, ez] > 0
    rx, ry, rz = ex[surv], ey[surv], ez[surv]
    if rx.size == 0:
        return

    for _ in range(max_grow_iters):
        if rx.size == 0:
            break
        adj6 = (
            body_crop[np.maximum(rx - 1, 0), ry, rz]
            | body_crop[np.minimum(rx + 1, cx - 1), ry, rz]
            | body_crop[rx, np.maximum(ry - 1, 0), rz]
            | body_crop[rx, np.minimum(ry + 1, cy - 1), rz]
            | body_crop[rx, ry, np.maximum(rz - 1, 0)]
            | body_crop[rx, ry, np.minimum(rz + 1, cz - 1)]
        )
        if np.any(adj6):
            body_crop[rx[adj6], ry[adj6], rz[adj6]] = True
            keep_rem = ~adj6
            rx, ry, rz = rx[keep_rem], ry[keep_rem], rz[keep_rem]
            continue

        # Check SO(3)-symmetric 1-voxel diagonal corner touch to `body_crop` (e.g. cranial incisor tip)
        bridged_any = False
        diag_hit = np.zeros(rx.size, dtype=bool)
        for dx in (-1, 0, 1):
            nx_i = np.clip(rx + dx, 0, cx - 1)
            for dy in (-1, 0, 1):
                ny_i = np.clip(ry + dy, 0, cy - 1)
                for dz in (-1, 0, 1):
                    if abs(dx) + abs(dy) + abs(dz) <= 1:
                        continue
                    nz_i = np.clip(rz + dz, 0, cz - 1)
                    hit = body_crop[nx_i, ny_i, nz_i]
                    if np.any(hit):
                        bridged_any = True
                        diag_hit |= hit
                        if dx != 0:
                            body_crop[nx_i[hit], ry[hit], rz[hit]] = True
                        if dy != 0:
                            body_crop[rx[hit], ny_i[hit], rz[hit]] = True
                        if dz != 0:
                            body_crop[rx[hit], ry[hit], nz_i[hit]] = True
                        if abs(dx) + abs(dy) + abs(dz) == 3:
                            body_crop[nx_i[hit], ny_i[hit], rz[hit]] = True
                            body_crop[nx_i[hit], ry[hit], nz_i[hit]] = True
                            body_crop[rx[hit], ny_i[hit], nz_i[hit]] = True
        if not bridged_any:
            break
        body_crop[rx[diag_hit], ry[diag_hit], rz[diag_hit]] = True
        keep_rem = ~diag_hit
        rx, ry, rz = rx[keep_rem], ry[keep_rem], rz[keep_rem]

    if rx.size > 0:
        seg_crop[rx, ry, rz] = 0


def compute_body_mask(
    ct_hu_ras,
    seg_mask_ras,
    voxel_spacing_mm,
    is_calibrated_hu=True,
    open_radius_mm=1.15,
    pre_harmonized_air=False,
):
    """Deterministic fallback mouse Body mask heuristic (used only when `mouse_body_v3.onnx` is unavailable or non-HU CT)."""
    sx = 2 if (voxel_spacing_mm[0] <= 0.25 and ct_hu_ras.shape[0] >= 48) else 1
    sy = 2 if (voxel_spacing_mm[1] <= 0.25 and ct_hu_ras.shape[1] >= 48) else 1
    sz = 2 if (voxel_spacing_mm[2] <= 0.25 and ct_hu_ras.shape[2] >= 48) else 1
    coarse_spacing = (voxel_spacing_mm[0] * sx, voxel_spacing_mm[1] * sy, voxel_spacing_mm[2] * sz)

    work_hu = ct_hu_ras
    if is_calibrated_hu and not pre_harmonized_air:
        hu_probe = ct_hu_ras[::sx, ::sy, ::sz]
        border_vals = lateral_border_values(hu_probe)
        border_p10 = float(np.percentile(border_vals, 10.0)) if border_vals.size > 0 else -1000.0
        if is_preclipped_air_hu(hu_probe, border_p10_hu=border_p10, wide_padded=True):
            work_hu = np.asarray(ct_hu_ras, dtype=np.float32).copy()
            work_hu[(work_hu >= -415.0) & (work_hu <= -395.0)] = -650.0

    if is_calibrated_hu:
        body_thresh = -450.0
        skin_thresh = -500.0
    else:
        p05, p98 = np.percentile(work_hu, [5.0, 98.0])
        span = max(float(p98 - p05), 1.0)
        body_thresh = float(p05) + 0.22 * span
        skin_thresh = float(p05) + 0.18 * span

    anatomy_mask = seg_mask_ras > 0
    internal_organs = (seg_mask_ras >= 1) & (seg_mask_ras <= 10)

    hu_coarse = work_hu[::sx, ::sy, ::sz]
    fg_coarse = (work_hu > body_thresh)[::sx, ::sy, ::sz].copy()
    anat_coarse = anatomy_mask[::sx, ::sy, ::sz]
    internal_coarse = internal_organs[::sx, ::sy, ::sz]

    active_z = np.flatnonzero(fg_coarse.any(axis=(0, 1)))
    cradle_strip = None
    if is_calibrated_hu and active_z.size >= 6:
        z0, z1 = int(active_z[0]), int(active_z[-1]) + 1
        hu_sub = hu_coarse[:, :, z0:z1]
        fg_sub = fg_coarse[:, :, z0:z1]
        solid_frac = np.mean(fg_sub, axis=2)
        anat_any = np.any(anat_coarse[:, :, z0:z1], axis=2)
        bone_any = np.any(hu_sub > 300.0, axis=2)
        cnt_z = np.maximum(1, np.sum(fg_sub, axis=2))
        mean_z = np.sum(np.where(fg_sub, hu_sub, 0.0), axis=2) / cnt_z
        var_z = np.sum(np.where(fg_sub, (hu_sub - mean_z[:, :, None]) ** 2, 0.0), axis=2) / cnt_z
        std_z = np.sqrt(np.maximum(0.0, var_z))

        plastic_xy = (solid_frac >= 0.45) & (~anat_any) & (~bone_any) & (mean_z >= -350.0) & (mean_z <= 260.0) & (std_z <= 85.0)
        rail_xy = (solid_frac >= 0.85) & (~anat_any) & (std_z <= 140.0)
        if np.any(plastic_xy) or np.any(rail_xy):
            seed_xy = plastic_xy | rail_xy
            bed_xy = seed_xy.copy()
            uniform_nonbone_xy = (solid_frac >= 0.45) & (~bone_any) & (mean_z >= -350.0) & (mean_z <= 260.0) & (std_z <= 85.0)
            row_frac = np.mean(seed_xy, axis=0)
            col_frac = np.mean(seed_xy, axis=1)
            if np.any(row_frac >= 0.18):
                bed_xy |= (row_frac >= 0.18)[None, :] & uniform_nonbone_xy
            if np.any(col_frac >= 0.18):
                bed_xy |= (col_frac >= 0.18)[:, None] & uniform_nonbone_xy

            protected = (
                ndimage.distance_transform_edt(~anat_coarse, sampling=coarse_spacing) <= 0.45
                if np.any(anat_coarse) else np.zeros_like(fg_coarse)
            )
            cradle_strip = ((bed_xy[:, :, None] & (hu_coarse <= 280.0)) | rail_xy[:, :, None]) & (~protected)
            fg_coarse &= ~cradle_strip

    eroded = ndimage.distance_transform_edt(fg_coarse, sampling=coarse_spacing) >= open_radius_mm
    labeled, num_cc = ndimage.label(eroded, structure=ndimage.generate_binary_structure(3, 2))
    keep_ids = []
    if num_cc > 0:
        ref_mask = internal_coarse if int(internal_coarse.sum()) >= 12 else anat_coarse
        skeleton_mask = hu_coarse > 350.0
        if np.any(ref_mask):
            organ_overlap = np.bincount(labeled[ref_mask], minlength=num_cc + 1)[1:]
            bone_overlap = np.bincount(labeled[skeleton_mask], minlength=num_cc + 1)[1:] if np.any(skeleton_mask) else np.zeros_like(organ_overlap)
            scores = organ_overlap + 2 * bone_overlap
            max_score = int(scores.max()) if scores.size > 0 else 0
            if max_score > 0:
                keep_ids = (np.flatnonzero((organ_overlap >= max(4, int(0.002 * ref_mask.sum()))) & (scores >= int(0.01 * max_score))) + 1).tolist()
                if not keep_ids:
                    keep_ids = [int(np.argmax(scores)) + 1]
        if not keep_ids:
            counts = np.bincount(labeled.ravel())[1:]
            keep_ids = [int(np.argmax(counts)) + 1]
        core_coarse = np.isin(labeled, keep_ids)
    else:
        core_coarse = anat_coarse.copy() if np.any(anat_coarse) else fg_coarse.copy()

    dilated_coarse = ndimage.distance_transform_edt(~core_coarse, sampling=coarse_spacing) <= (open_radius_mm + 0.25)
    if cradle_strip is not None:
        dilated_coarse &= ~cradle_strip

    ux = np.minimum(np.arange(work_hu.shape[0]) // sx, dilated_coarse.shape[0] - 1)
    uy = np.minimum(np.arange(work_hu.shape[1]) // sy, dilated_coarse.shape[1] - 1)
    uz = np.minimum(np.arange(work_hu.shape[2]) // sz, dilated_coarse.shape[2] - 1)
    body_mask = (dilated_coarse[np.ix_(ux, uy, uz)] & (work_hu > skin_thresh)) | anatomy_mask
    body_mask = fill_2d_slice_holes(body_mask)
    body_mask = fill_3d_holes(body_mask)
    return body_mask | anatomy_mask


def save_nifti_mask(mask_3d, reference_img, output_path):
    """Save a 3D uint8 mask NIfTI preserving the input image's shape, affine, and header."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_data = np.asarray(mask_3d, dtype=np.uint8)
    if len(reference_img.shape) > 3:
        out_data = out_data[(Ellipsis,) + (None,) * (len(reference_img.shape) - 3)]

    header = reference_img.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1.0, 0.0)
    out_img = nib.Nifti1Image(out_data, reference_img.affine, header)

    if output_path.name.lower().endswith(".nii.gz"):
        with gzip.open(output_path, "wb", compresslevel=1) as gz_file:
            out_img.to_file_map({"image": nib.FileHolder(fileobj=gz_file)})
    else:
        nib.save(out_img, str(output_path))
    return output_path
