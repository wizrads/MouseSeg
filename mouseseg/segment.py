"""Pure-CPU 3D mouse CT segmentation pipeline using ONNX Runtime."""

import gzip
import io
import json
import math
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import onnxruntime as ort
from scipy import ndimage

from .body import (
    _CONN6,
    _dilate6_bool,
    compute_body_mask,
    fast_apply_native_body_filter_v3,
    fill_2d_slice_holes,
    is_preclipped_air_hu,
    lateral_border_values,
    load_body_model,
    predict_body_coarse_96_only,
    predict_body_mask_v3_onnx,
    save_nifti_mask,
)
from .pose import (
    ORIENTATIONS_24,
    apply_inverse_orient,
    apply_orient,
    inverse_permute_spacing,
    load_pose_model,
    predict_pose_24,
)
from .postprocess import (
    STRUCTURE_NAMES,
    clean_organ_masks,
    clean_tumor_mask,
    finalize_organ_predictions,
    keep_largest_components,
    resolve_organ_tumor_overlap,
)


def load_onnx_model(onnx_path, num_threads=4):
    """Load an ONNX model on CPU and return `(session, config_dict)`."""
    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(num_threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    custom_map = session.get_modelmeta().custom_metadata_map or {}
    config = {}
    for key in ("mouseseg_config", "mouseseg_config_json"):
        if key in custom_map:
            config = json.loads(custom_map[key])
            break

    in_shape = session.get_inputs()[0].shape
    out_shapes = [o.shape for o in session.get_outputs()]
    in_channels = int(config.get("in_channels", in_shape[1] if isinstance(in_shape[1], int) else 2))
    default_num_oar = 1 if len(out_shapes) == 1 else (int(out_shapes[0][1]) if isinstance(out_shapes[0][1], int) else 12)
    num_oar_classes = int(config.get("num_oar_classes", default_num_oar))
    tumor_only = bool(config.get("tumor_only", num_oar_classes <= 1))

    config.setdefault("in_channels", in_channels)
    config.setdefault("num_oar_classes", num_oar_classes)
    config.setdefault("tumor_only", tumor_only)
    config.setdefault("tumor_label_id", 12)
    config.setdefault("spatial_divisor", 16)
    config.setdefault("target_spacing_mm", [0.2, 0.2, 0.2])
    config.setdefault("hu_windows", [[-400.0, 1000.0]] if tumor_only else [[-1000.0, 3000.0], [-400.0, 1000.0]])
    config.setdefault("harmonize_air_floor", True)
    config.setdefault("soft_tissue_calib_target_hu", 45.0)
    config.setdefault("soft_tissue_max_shift_hu", 25.0)
    config.setdefault("window_slices", int(config.get("recommended_max_3d_depth_voxels", 128)))
    config.setdefault("window_overlap", float(config.get("recommended_window_overlap", 0.25)))
    config["_ort_threads"] = int(num_threads)
    return session, config


def load_ct_nifti(path):
    """Load a 3D NIfTI CT image (including singleton trailing dims), repair unit sform if needed, and return HU scaling."""
    path = Path(path)
    try:
        img = nib.load(str(path))
    except Exception:
        with gzip.open(path, "rb") as gz_file:
            buf = io.BytesIO(gz_file.read())
        img = nib.Nifti1Image.from_file_map({"image": nib.FileHolder(filename=str(path), fileobj=buf)})

    if len(img.shape) < 3 or any(s != 1 for s in img.shape[3:]):
        raise ValueError(f"Expected a 3D CT scan, got shape {img.shape}")

    geom_affine = np.array(img.affine, dtype=np.float64)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if hasattr(img, "get_sform") and hasattr(img, "get_qform"):
        sform, scode = img.get_sform(coded=True)
        qform, qcode = img.get_qform(coded=True)
        if scode > 0 and np.allclose(np.abs(np.diag(sform)[:3]), 1.0, atol=1e-3) and not np.allclose(zooms, 1.0, atol=1e-3):
            if qcode > 0 and not np.allclose(np.abs(np.diag(qform)[:3]), 1.0, atol=1e-3):
                geom_affine = np.array(qform, dtype=np.float64)
            else:
                geom_affine = np.diag([zooms[0], zooms[1], zooms[2], 1.0])
                geom_affine[:3, 3] = sform[:3, 3]

    if nib.is_proxy(img.dataobj) and hasattr(img.dataobj, "get_unscaled"):
        raw_3d = np.asanyarray(img.dataobj.get_unscaled()).reshape(img.shape[:3])
        raw_slope = getattr(img.dataobj, "slope", 1.0)
        raw_inter = getattr(img.dataobj, "inter", 0.0)
        slope = float(raw_slope) if raw_slope is not None and np.isfinite(raw_slope) and float(raw_slope) != 0.0 else 1.0
        inter = float(raw_inter) if raw_inter is not None and np.isfinite(raw_inter) else 0.0
    else:
        raw_3d = np.asanyarray(img.dataobj).reshape(img.shape[:3])
        slope, inter = 1.0, 0.0

    voxel_spacing_mm = tuple(float(v) for v in nib.affines.voxel_sizes(geom_affine)[:3])
    return img, raw_3d, slope, inter, geom_affine, voxel_spacing_mm


def reorient_to_ras(volume_3d, affine):
    """Reorient a 3D volume to canonical RAS (Right, Anterior, Superior) orientation."""
    in_ornt = nib.orientations.io_orientation(affine)
    ras_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    to_ras = nib.orientations.ornt_transform(in_ornt, ras_ornt)
    from_ras = nib.orientations.ornt_transform(ras_ornt, in_ornt)
    ras_affine = affine @ nib.orientations.inv_ornt_aff(to_ras, volume_3d.shape)
    ras_spacing_mm = tuple(float(v) for v in nib.affines.voxel_sizes(ras_affine)[:3])
    return nib.orientations.apply_orientation(volume_3d, to_ras), ras_spacing_mm, from_ras


def _soft_enclosed_mouse_core(sub_hu, sp):
    """Build soft-tissue-enclosed mouse mask and 1.8 mm eroded interior core on a coarse grid."""
    soft_ring = (sub_hu > -280.0) & (sub_hu < 320.0)
    soft_enc = fill_2d_slice_holes(soft_ring)
    padded = np.pad(soft_enc, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=False)
    core = ndimage.distance_transform_edt(padded, sampling=sp)[1:-1, 1:-1, :] >= 1.8
    if not np.any(core):
        core = soft_enc
    lbl, num_cc = ndimage.label(core, structure=ndimage.generate_binary_structure(3, 2))
    if num_cc > 1:
        core = lbl == (int(np.argmax(np.bincount(lbl.ravel())[1:])) + 1)
    return soft_enc, core


def estimate_mouse_pose_and_mask_cradle(raw_ras, spacing_mm, slope=1.0, inter=0.0, auto_pose=True):
    """Strip external high-HU Z-persistent scanner cradles and optionally estimate canonical prone RAS pose."""
    strides = [max(1, raw_ras.shape[i] // 160, int(round(0.45 / max(spacing_mm[i], 1e-4)))) for i in range(3)]
    eff_slope = slope if slope != 0.0 else 1.0
    sub = np.asarray(raw_ras[::strides[0], ::strides[1], ::strides[2]], dtype=np.float32) * np.float32(eff_slope) + np.float32(inter)
    sp = tuple(spacing_mm[i] * strides[i] for i in range(3))

    border_vals = lateral_border_values(sub)
    border_p10 = float(np.percentile(border_vals, 10.0)) if border_vals.size > 0 else -1000.0
    is_calibrated_hu = border_p10 < -350.0
    if not is_calibrated_hu:
        if not auto_pose:
            return raw_ras, spacing_mm, slope, inter, (0, 1, 2), 0, False
        p05, p995 = np.percentile(sub, [5.0, 99.5])
        if p995 - p05 > 1e-3:
            sub = -1000.0 + (sub - float(p05)) * (2800.0 / float(p995 - p05))

    soft_enc, core = _soft_enclosed_mouse_core(sub, sp)

    # 1. Detect if the mouse long axis lies along X or Y instead of Z
    perm = (0, 1, 2)
    if auto_pose and sub.shape[2] * sp[2] >= 18.0:
        spans = [float(sub.shape[i] * sp[i]) for i in range(3)]
        for ax in range(3):
            idx = np.flatnonzero(core.any(axis=tuple(j for j in range(3) if j != ax)))
            if idx.size > 1:
                spans[ax] = float((idx[-1] - idx[0] + 1) * sp[ax])
        max_ax = int(np.argmax(spans))
        if max_ax != 2 and spans[max_ax] > max(20.0, 1.25 * spans[2]):
            perm = (1, 2, 0) if max_ax == 0 else (0, 2, 1)
            raw_ras = np.transpose(raw_ras, perm)
            spacing_mm = tuple(spacing_mm[p] for p in perm)
            strides = [strides[p] for p in perm]
            sub = np.transpose(sub, perm).copy()
            sp = tuple(sp[p] for p in perm)
            soft_enc, core = _soft_enclosed_mouse_core(sub, sp)

    # 2. Mask external high-HU (> 300 HU) Z-persistent (>= 60% Z span) composite cradles to -1000 HU
    if is_calibrated_hu and sub.shape[2] >= 24:
        hi_z_frac = np.mean(sub > 300.0, axis=2)
        dense_z_frac = np.mean(sub > 450.0, axis=2)
        enc_xy_frac = np.mean(soft_enc, axis=2)
        core_xy_frac = np.mean(core, axis=2)
        seed_cradle_xy = (hi_z_frac >= 0.60) & (dense_z_frac >= 0.25) & (enc_xy_frac < 0.20)
        if np.any(seed_cradle_xy):
            grow_cradle_xy = (hi_z_frac >= 0.50) & (core_xy_frac < 0.20)
            lbl_xy, _ = ndimage.label(seed_cradle_xy | grow_cradle_xy, structure=ndimage.generate_binary_structure(2, 2))
            cradle_xy = np.isin(lbl_xy, np.unique(lbl_xy[seed_cradle_xy])) & (lbl_xy > 0)
            cradle_xy_pad = ndimage.binary_dilation(cradle_xy, iterations=2) & (core_xy_frac < 0.15)
            mouse_env = ndimage.distance_transform_edt(~core, sampling=sp) <= 2.8

            sub_strip = (
                (cradle_xy_pad[:, :, None] & (~core) & (sub > 200.0))
                | (cradle_xy[:, :, None] & (~soft_enc) & (sub > -350.0))
                | ((~mouse_env) & (sub > -350.0))
            )
            sub = np.where(sub_strip, np.float32(-1000.0), sub)

            ux = np.minimum(np.arange(raw_ras.shape[0]) // strides[0], sub.shape[0] - 1)
            uy = np.minimum(np.arange(raw_ras.shape[1]) // strides[1], sub.shape[1] - 1)
            uz = np.minimum(np.arange(raw_ras.shape[2]) // strides[2], sub.shape[2] - 1)
            if eff_slope != 1.0 or inter != 0.0:
                raw_ras = raw_ras.astype(np.float32, copy=True) * np.float32(eff_slope) + np.float32(inter)
                eff_slope = slope = 1.0
                inter = 0.0
            else:
                raw_ras = raw_ras.copy()
            fill_raw = raw_ras.dtype.type(-1000) if np.issubdtype(raw_ras.dtype, np.integer) else np.float32(-1000.0)
            cx_full = cradle_xy_pad[np.ix_(ux, uy)]
            cseed_full = cradle_xy[np.ix_(ux, uy)]
            for z0 in range(0, raw_ras.shape[2], 64):
                z1 = min(raw_ras.shape[2], z0 + 64)
                uz_sl = uz[z0:z1]
                sl = raw_ras[:, :, z0:z1]
                core_sl = core[np.ix_(ux, uy, uz_sl)]
                enc_sl = soft_enc[np.ix_(ux, uy, uz_sl)]
                env_sl = mouse_env[np.ix_(ux, uy, uz_sl)]
                drop = (
                    (cx_full[:, :, None] & (~core_sl) & (sl > 200))
                    | (cseed_full[:, :, None] & (~enc_sl) & (sl > -350))
                    | ((~env_sl) & (sl > -350))
                )
                sl[drop] = fill_raw

    if not auto_pose or sub.shape[2] * sp[2] < 18.0:
        return raw_ras, spacing_mm, slope, inter, perm, 0, False

    # 3. Cranial-caudal polarity (z_flip): aerated thoracic lungs (+Z) vs solid abdomen (-Z)
    lungs = (soft_enc & (~(sub > -350.0))) & (sub >= -880.0) & (sub <= -220.0)
    abdomen = soft_enc & (sub > -150.0) & (sub < 700.0)
    lung_z = lungs.sum(axis=(0, 1)).astype(np.float64)
    abd_z = abdomen.sum(axis=(0, 1)).astype(np.float64)
    z_coords = np.arange(sub.shape[2], dtype=np.float64) * sp[2]
    z_flip = bool(
        lung_z.sum() >= 4
        and abd_z.sum() > 0
        and ((lung_z * z_coords).sum() / lung_z.sum() - (abd_z * z_coords).sum() / abd_z.sum()) < -1.5
    )

    # 4. Axial roll k_rot90 in {0, 1, 2, 3}: per-slice soft-tissue minus largest-2D-bone centroid over trunk
    sub_z = np.flip(sub, axis=2) if z_flip else sub
    enc_z = np.flip(soft_enc, axis=2) if z_flip else soft_enc
    act_z = np.flatnonzero(enc_z.any(axis=(0, 1)))
    za0, za1 = (int(act_z[0]), int(act_z[-1]) + 1) if act_z.size > 0 else (0, sub_z.shape[2])
    tz0 = za0 + int(0.25 * (za1 - za0))
    tz1 = za0 + max(tz0 - za0 + 1, int(0.70 * (za1 - za0)))

    dxs, dys = [], []
    conn_2d = ndimage.generate_binary_structure(2, 2)
    for z in range(tz0, tz1):
        sl_hu = sub_z[:, :, z]
        sl_enc = enc_z[:, :, z]
        soft_m = sl_enc & (sl_hu >= -200.0) & (sl_hu < 350.0)
        bone_m = sl_enc & (sl_hu >= 450.0)
        if np.count_nonzero(bone_m) < 3:
            bone_m = sl_enc & (sl_hu >= 320.0)
        if np.count_nonzero(soft_m) < 20 or np.count_nonzero(bone_m) < 3:
            continue
        lbl_b, num_b = ndimage.label(bone_m, structure=conn_2d)
        big_bone = lbl_b == (int(np.argmax(np.bincount(lbl_b.ravel())[1:])) + 1)
        sx_i, sy_i = np.nonzero(soft_m)
        bx_i, by_i = np.nonzero(big_bone)
        dxs.append((float(sx_i.mean()) - float(bx_i.mean())) * sp[0])
        dys.append((float(sy_i.mean()) - float(by_i.mean())) * sp[1])

    med_dx = float(np.median(dxs)) if dxs else 0.0
    med_dy = float(np.median(dys)) if dys else 0.0
    scores = {0: med_dy, 1: med_dx, 2: -med_dy, 3: -med_dx}
    best_k = 0 if scores[0] >= 1.8 else max(scores, key=scores.get)
    if scores[best_k] < 1.0:
        best_k = 0

    if best_k:
        raw_ras = np.rot90(raw_ras, k=best_k, axes=(0, 1))
        if best_k % 2 == 1:
            spacing_mm = (spacing_mm[1], spacing_mm[0], spacing_mm[2])
    if z_flip:
        raw_ras = np.flip(raw_ras, axis=2)

    return raw_ras, spacing_mm, slope, inter, perm, best_k, z_flip


def estimate_mouse_pose(raw_ras, spacing_mm, slope=1.0, inter=0.0):
    """Estimate canonical prone `(perm, k_rot90, z_flip)` pose from CT anatomy."""
    _, _, _, _, perm, k_rot90, z_flip = estimate_mouse_pose_and_mask_cradle(
        raw_ras, spacing_mm, slope=slope, inter=inter, auto_pose=True
    )
    return perm, k_rot90, z_flip


def find_mouse_bounding_box(raw_ras, spacing_mm, slope=1.0, inter=0.0, margin_mm=3.5):
    """Find a padded 3D bounding box `(x0, x1, y0, y1, z0, z1)` around the mouse body."""
    nx, ny, nz = raw_ras.shape
    sx, sy, sz = [max(1, raw_ras.shape[i] // 160, int(round(0.40 / max(spacing_mm[i], 1e-4)))) for i in range(3)]
    sub = raw_ras[::sx, ::sy, ::sz]
    eff_slope = slope if slope != 0.0 else 1.0
    sub_hu = np.asarray(sub, dtype=np.float32) * eff_slope + inter
    border_p10 = float(np.percentile(lateral_border_values(sub_hu), 10.0))

    if is_preclipped_air_hu(sub_hu, border_p10_hu=border_p10, wide_padded=True):
        sub_hu = sub_hu.copy()
        sub_hu[(sub_hu >= -415.0) & (sub_hu <= -395.0)] = -1000.0
        border_p10 = float(np.percentile(lateral_border_values(sub_hu), 10.0))

    if border_p10 < -350.0:
        fg_coarse = sub_hu > -500.0
    else:
        p05, p98 = np.percentile(sub_hu, [5.0, 98.0])
        if p98 - p05 <= 1e-3:
            return (0, nx, 0, ny, 0, nz)
        fg_coarse = sub_hu > (float(p05) + 0.20 * float(p98 - p05))

    if not np.any(fg_coarse):
        return (0, nx, 0, ny, 0, nz)

    # Suppress thin scanner cradle rails extruded along Z
    if border_p10 < -350.0 and fg_coarse.shape[2] >= 40:
        nz_c = fg_coarse.shape[2]
        z_count = fg_coarse.sum(axis=2)
        persistent = z_count >= int(math.ceil(0.80 * nz_c))
        if persistent.any() and not persistent.all():
            sp_xy = max(min(spacing_mm[0] * sx, spacing_mm[1] * sy), 1e-4)
            erode_iters = max(1, int(round(2.6 / sp_xy)))
            cross_2d = ndimage.generate_binary_structure(2, 1)
            torso = ndimage.binary_erosion(z_count >= int(math.ceil(0.50 * nz_c)), structure=cross_2d, iterations=erode_iters)
            torso = ndimage.binary_dilation(torso, structure=cross_2d, iterations=erode_iters + 2)
            rail = persistent & (~torso)
            if rail.any():
                rail = ndimage.binary_dilation(rail, structure=cross_2d, iterations=2) & (~torso)
                if np.any(fg_coarse & (~rail[:, :, None])):
                    fg_coarse = fg_coarse & (~rail[:, :, None])

    labeled, num_cc = ndimage.label(fg_coarse, structure=ndimage.generate_binary_structure(3, 2))
    if num_cc > 1:
        counts = np.bincount(labeled.ravel())[1:]
        keep_ids = np.flatnonzero(counts >= max(8, int(0.04 * int(counts.max())))) + 1
        fg_coarse = np.isin(labeled, keep_ids)

    xs = np.flatnonzero(fg_coarse.any(axis=(1, 2)))
    ys = np.flatnonzero(fg_coarse.any(axis=(0, 2)))
    zs = np.flatnonzero(fg_coarse.any(axis=(0, 1)))
    if xs.size == 0 or ys.size == 0 or zs.size == 0:
        return (0, nx, 0, ny, 0, nz)

    pad = [int(math.ceil(margin_mm / max(s, 1e-4))) for s in spacing_mm]
    return (
        max(0, int(xs[0] * sx) - pad[0]), min(nx, int((xs[-1] + 1) * sx) + pad[0]),
        max(0, int(ys[0] * sy) - pad[1]), min(ny, int((ys[-1] + 1) * sy) + pad[1]),
        max(0, int(zs[0] * sz) - pad[2]), min(nz, int((zs[-1] + 1) * sz) + pad[2]),
    )


def _axis_resample_weights(in_len, out_len):
    """Build 1D resampling matrix using anti-aliased box averaging when downsampling >1.25x."""
    weights = np.zeros((out_len, in_len), dtype=np.float32)
    scale = in_len / float(out_len)
    if scale > 1.25:
        lo = np.arange(out_len, dtype=np.float64)[:, None] * scale
        hi = np.minimum(float(in_len), lo + scale)
        idx = np.arange(in_len, dtype=np.float64)[None, :]
        weights[:] = (np.maximum(0.0, np.minimum(hi, idx + 1.0) - np.maximum(lo, idx)) / scale).astype(np.float32)
    else:
        pos = np.clip((np.arange(out_len, dtype=np.float64) + 0.5) * scale - 0.5, 0.0, max(0.0, in_len - 1.0))
        i0 = np.minimum(np.floor(pos).astype(np.int32), max(0, in_len - 1))
        i1 = np.minimum(i0 + 1, max(0, in_len - 1))
        frac = (pos - i0).astype(np.float32)
        rows = np.arange(out_len, dtype=np.int32)
        weights[rows, i0] += 1.0 - frac
        weights[rows, i1] += frac
    return weights


def resample_volume(volume_3d, out_shape, slope=1.0, inter=0.0):
    """Resample a 3D CT array to `out_shape` in float32 physical HU."""
    if volume_3d.shape == out_shape:
        return volume_3d.astype(np.float32, copy=True) * np.float32(slope) + np.float32(inter)

    cur = np.ascontiguousarray(volume_3d, dtype=np.float32)
    for axis in sorted(range(3), key=lambda a: out_shape[a] / max(cur.shape[a], 1)):
        if cur.shape[axis] == out_shape[axis]:
            continue
        w = _axis_resample_weights(cur.shape[axis], out_shape[axis])
        if axis == 0:
            cur = (w @ cur.reshape(cur.shape[0], -1)).reshape(out_shape[0], cur.shape[1], cur.shape[2])
        elif axis == 1:
            cur = np.matmul(w, cur)
        else:
            cur = (cur.reshape(-1, cur.shape[2]) @ np.ascontiguousarray(w.T)).reshape(cur.shape[0], cur.shape[1], out_shape[2])
    return cur * np.float32(slope) + np.float32(inter)


def fast_resample_volume_to_dhw(volume_3d, out_shape_ras, slope=1.0, inter=0.0):
    """Chunked anti-aliased resampling directly into (Z, X, Y) float32 without materializing a full-res float32 copy."""
    nx, ny, nz = volume_3d.shape
    ox, oy, oz = out_shape_ras
    if (nx, ny, nz) == (ox, oy, oz):
        out = np.ascontiguousarray(np.transpose(volume_3d, (2, 0, 1)), dtype=np.float32)
        if slope != 1.0 or inter != 0.0:
            out *= np.float32(slope)
            out += np.float32(inter)
        return out

    wx = _axis_resample_weights(nx, ox)
    wy = _axis_resample_weights(ny, oy)
    wz = _axis_resample_weights(nz, oz)

    if (nx * ny) > int(1.5 * ox * oy) and nz >= 64:
        wy_t = np.ascontiguousarray(wy.T)
        xy_reduced = np.empty((nz, ox, oy), dtype=np.float32)
        for z0 in range(0, nz, 64):
            z1 = min(nz, z0 + 64)
            bz = z1 - z0
            slab = np.asarray(volume_3d[:, :, z0:z1], dtype=np.float32)
            cx = (wx @ slab.reshape(nx, ny * bz)).reshape(ox, ny, bz)
            cx_zxy = np.transpose(cx, (2, 0, 1))
            xy_reduced[z0:z1] = (cx_zxy.reshape(bz * ox, ny) @ wy_t).reshape(bz, ox, oy)
        out = (wz @ xy_reduced.reshape(nz, ox * oy)).reshape(oz, ox, oy)
        if slope != 1.0 or inter != 0.0:
            out *= np.float32(slope)
            out += np.float32(inter)
        return np.ascontiguousarray(out, dtype=np.float32)

    res_ras = resample_volume(volume_3d, out_shape_ras, slope=slope, inter=inter)
    return np.ascontiguousarray(np.transpose(res_ras, (2, 0, 1)), dtype=np.float32)


def resize_nearest_3d(mask_3d, target_shape):
    """Contiguous Z-first nearest-neighbor 3D resize (3-5x faster on high-res micro-CT)."""
    if mask_3d.shape == target_shape:
        return mask_3d.copy()
    rx, ry, rz = mask_3d.shape
    tx, ty, tz = target_shape
    ix = np.clip(np.floor((np.arange(tx, dtype=np.float32) + 0.5) * np.float32(rx / max(tx, 1))).astype(np.int32), 0, rx - 1)
    iy = np.clip(np.floor((np.arange(ty, dtype=np.float32) + 0.5) * np.float32(ry / max(ty, 1))).astype(np.int32), 0, ry - 1)
    iz = np.clip(np.floor((np.arange(tz, dtype=np.float32) + 0.5) * np.float32(rz / max(tz, 1))).astype(np.int32), 0, rz - 1)
    out = np.empty(target_shape, dtype=mask_3d.dtype)
    tmp_z = np.take(mask_3d, iz, axis=2)
    tmp_yz = np.take(tmp_z, iy, axis=1)
    del tmp_z
    np.take(tmp_yz, ix, axis=0, out=out)
    return out


fast_resize_nearest_3d = resize_nearest_3d


def _smooth_binomial_3d(field_3d):
    """Apply 1 pass of separable 3D [0.25, 0.5, 0.25] binomial smoothing with clamped borders."""
    px = np.pad(field_3d, ((1, 1), (0, 0), (0, 0)), mode="edge")
    fx = np.float32(0.25) * (px[:-2] + px[2:]) + np.float32(0.5) * px[1:-1]
    py = np.pad(fx, ((0, 0), (1, 1), (0, 0)), mode="edge")
    fy = np.float32(0.25) * (py[:, :-2] + py[:, 2:]) + np.float32(0.5) * py[:, 1:-1]
    pz = np.pad(fy, ((0, 0), (0, 0), (1, 1)), mode="edge")
    return np.float32(0.25) * (pz[:, :, :-2] + pz[:, :, 2:]) + np.float32(0.5) * pz[:, :, 1:-1]


def _trilinear_axis_map(fg_lo, fg_hi, res_len, target_len):
    """Map foreground bounds [fg_lo, fg_hi) onto tight target indices and linear interpolation weights."""
    r0, r1 = max(0, fg_lo - 2), min(res_len, fg_hi + 2)
    sub_len = r1 - r0
    pos_all = np.clip(
        (np.arange(target_len, dtype=np.float64) + 0.5) * (res_len / float(max(target_len, 1))) - 0.5,
        0.0,
        max(0.0, res_len - 1.0),
    )
    active = np.flatnonzero((pos_all >= max(0.0, fg_lo - 1.5)) & (pos_all <= min(res_len - 1.0, (fg_hi - 1) + 1.5)))
    if active.size == 0:
        return r0, r1, 0, 0, None
    t0, t1 = int(active[0]), int(active[-1]) + 1
    loc = np.clip(pos_all[t0:t1] - r0, 0.0, max(0.0, sub_len - 1.0))
    i0 = np.minimum(np.floor(loc).astype(np.int32), max(0, sub_len - 1))
    i1 = np.minimum(i0 + 1, max(0, sub_len - 1))
    frac = (loc - i0).astype(np.float32)
    w = np.zeros((t1 - t0, sub_len), dtype=np.float32)
    rows = np.arange(t1 - t0)
    w[rows, i0] += np.float32(1.0) - frac
    w[rows, i1] += frac
    return r0, r1, t0, t1, w


def _smooth_trilinear_blocks(bin_3d, target_shape):
    """Smooth a 3D boolean mask on its tight bbox and yield 64-slice trilinearly upsampled blocks."""
    xs = np.flatnonzero(bin_3d.any(axis=(1, 2)))
    if xs.size == 0:
        return
    fx0, fx1 = int(xs[0]), int(xs[-1]) + 1
    ys = np.flatnonzero(bin_3d[fx0:fx1].any(axis=(0, 2)))
    fy0, fy1 = int(ys[0]), int(ys[-1]) + 1
    zs = np.flatnonzero(bin_3d[fx0:fx1, fy0:fy1].any(axis=(0, 1)))
    fz0, fz1 = int(zs[0]), int(zs[-1]) + 1

    rx0, rx1, tx0, tx1, wx = _trilinear_axis_map(fx0, fx1, bin_3d.shape[0], target_shape[0])
    ry0, ry1, ty0, ty1, wy = _trilinear_axis_map(fy0, fy1, bin_3d.shape[1], target_shape[1])
    rz0, rz1, tz0, tz1, wz = _trilinear_axis_map(fz0, fz1, bin_3d.shape[2], target_shape[2])
    if wx is None or wy is None or wz is None:
        return

    sm = _smooth_binomial_3d(bin_3d[rx0:rx1, ry0:ry1, rz0:rz1].astype(np.float32))
    sx, sy, sz = sm.shape
    tx, ty, tz = tx1 - tx0, ty1 - ty0, tz1 - tz0
    sm_flat = sm.reshape(-1, sz)
    wz_t = np.ascontiguousarray(wz.T)
    for z_s in range(0, tz, 64):
        z_e = min(tz, z_s + 64)
        bz = z_e - z_s
        cz = (sm_flat @ wz_t[:, z_s:z_e]).reshape(sx, sy, bz)
        cy = np.matmul(wy, cz)
        val = (wx @ cy.reshape(sx, -1)).reshape(tx, ty, bz)
        yield tx0, tx1, ty0, ty1, tz0 + z_s, tz0 + z_e, val


def smooth_and_upsample_binary(mask_res_ras, target_shape):
    """Smooth a binary mask with 1-pass [0.25, 0.5, 0.25] 3D kernel and trilinearly upsample (>= 0.5)."""
    out_bool = np.zeros(target_shape, dtype=bool)
    for x0, x1, y0, y1, z0, z1, val in _smooth_trilinear_blocks(mask_res_ras, target_shape):
        out_bool[x0:x1, y0:y1, z0:z1] = val >= np.float32(0.5)
    return out_bool


def _cell_min_max_8(arr):
    """Compute min and max across every 2x2x2 coarse cell in 3 separable passes."""
    mn = np.minimum(arr[:-1, :, :], arr[1:, :, :]) if arr.shape[0] > 1 else arr
    mx = np.maximum(arr[:-1, :, :], arr[1:, :, :]) if arr.shape[0] > 1 else arr
    if arr.shape[1] > 1:
        mn = np.minimum(mn[:, :-1, :], mn[:, 1:, :])
        mx = np.maximum(mx[:, :-1, :], mx[:, 1:, :])
    if arr.shape[2] > 1:
        mn = np.minimum(mn[:, :, :-1], mn[:, :, 1:])
        mx = np.maximum(mx[:, :, :-1], mx[:, :, 1:])
    return mn, mx


def fast_boundary_smooth_and_upsample_masks(seg_res_ras, target_shape, tumor_id=12, do_binomial=True):
    """Straddle-isosurface boundary-only smoothing & trilinear upsampling keeping Trachea (9) & Bone (10) crisp."""
    rx, ry, rz = seg_res_ras.shape
    tx, ty, tz = target_shape

    if (rx, ry, rz) == (tx, ty, tz):
        if not do_binomial:
            return seg_res_ras.copy()
        out_seg = np.zeros(target_shape, dtype=np.uint8)
        sharp = (seg_res_ras == 9) | (seg_res_ras == 10)
        if np.any(sharp):
            out_seg[sharp] = seg_res_ras[sharp]
        present = {int(c) for c in np.unique(seg_res_ras).tolist() if c > 0}
        soft_ids = [c for c in range(1, 9) if c in present]
        if soft_ids:
            best_score = np.zeros(target_shape, dtype=np.uint8)
            for cid in soft_ids:
                m = seg_res_ras == cid
                xs = np.flatnonzero(m.any(axis=(1, 2)))
                if xs.size == 0:
                    continue
                x0, x1 = max(0, int(xs[0]) - 2), min(rx, int(xs[-1]) + 3)
                ys = np.flatnonzero(m[x0:x1].any(axis=(0, 2)))
                y0, y1 = max(0, int(ys[0]) - 2), min(ry, int(ys[-1]) + 3)
                zs = np.flatnonzero(m[x0:x1, y0:y1].any(axis=(0, 1)))
                z0, z1 = max(0, int(zs[0]) - 2), min(rz, int(zs[-1]) + 3)
                sm = _smooth_binomial_3d(m[x0:x1, y0:y1, z0:z1].astype(np.float32))
                sc = np.rint(np.clip(sm, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)).astype(np.uint8)
                osub = out_seg[x0:x1, y0:y1, z0:z1]
                bsub = best_score[x0:x1, y0:y1, z0:z1]
                win = (sc >= 128) & (sc > bsub) & (osub != 9) & (osub != 10)
                osub[win] = np.uint8(cid)
                bsub[win] = sc[win]
        if tumor_id in present:
            m = seg_res_ras == tumor_id
            xs = np.flatnonzero(m.any(axis=(1, 2)))
            if xs.size > 0:
                x0, x1 = max(0, int(xs[0]) - 2), min(rx, int(xs[-1]) + 3)
                ys = np.flatnonzero(m[x0:x1].any(axis=(0, 2)))
                y0, y1 = max(0, int(ys[0]) - 2), min(ry, int(ys[-1]) + 3)
                zs = np.flatnonzero(m[x0:x1, y0:y1].any(axis=(0, 1)))
                z0, z1 = max(0, int(zs[0]) - 2), min(rz, int(zs[-1]) + 3)
                sm = _smooth_binomial_3d(m[x0:x1, y0:y1, z0:z1].astype(np.float32))
                sc = np.rint(np.clip(sm, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)).astype(np.uint8)
                osub = out_seg[x0:x1, y0:y1, z0:z1]
                osub[(sc >= 128) & (osub == 0)] = np.uint8(tumor_id)
        return out_seg

    out_seg = resize_nearest_3d(seg_res_ras, target_shape)
    present = {int(c) for c in np.unique(seg_res_ras).tolist() if (1 <= c <= 8) or c == tumor_id}
    if not present:
        return out_seg
    soft_ids = [c for c in range(1, 9) if c in present]
    has_tumor = tumor_id in present

    i0_list, i1_list, frac_list = [], [], []
    for r_len, t_len in ((rx, tx), (ry, ty), (rz, tz)):
        pos = np.clip(
            (np.arange(t_len, dtype=np.float64) + 0.5) * (r_len / float(max(t_len, 1))) - 0.5,
            0.0,
            max(0.0, r_len - 1.0),
        )
        i0 = np.minimum(np.floor(pos).astype(np.int32), max(0, r_len - 1))
        i1 = np.minimum(i0 + 1, max(0, r_len - 1))
        frac = (pos - i0).astype(np.float32)
        i0_list.append(i0)
        i1_list.append(i1)
        frac_list.append(frac)

    i0x, i1x, fx = i0_list[0], i1_list[0], frac_list[0]
    i0y, i1y, fy = i0_list[1], i1_list[1], frac_list[1]
    i0z, i1z, fz = i0_list[2], i1_list[2], frac_list[2]

    sm_fields = {}
    cell_straddle = np.zeros((rx, ry, rz), dtype=bool)
    any_soft_pos = np.zeros((rx, ry, rz), dtype=np.uint8)

    for cid in soft_ids + ([tumor_id] if has_tumor else []):
        m = seg_res_ras == cid
        xs = np.flatnonzero(m.any(axis=(1, 2)))
        if xs.size == 0:
            continue
        cx0, cx1 = max(0, int(xs[0]) - 2), min(rx, int(xs[-1]) + 3)
        ys = np.flatnonzero(m[cx0:cx1].any(axis=(0, 2)))
        cy0, cy1 = max(0, int(ys[0]) - 2), min(ry, int(ys[-1]) + 3)
        zs = np.flatnonzero(m[cx0:cx1, cy0:cy1].any(axis=(0, 1)))
        cz0, cz1 = max(0, int(zs[0]) - 2), min(rz, int(zs[-1]) + 3)

        sub_m = m[cx0:cx1, cy0:cy1, cz0:cz1]
        sub_f = _smooth_binomial_3d(sub_m.astype(np.float32)) if do_binomial else sub_m.astype(np.float32)
        sm_fields[cid] = (cx0, cx1, cy0, cy1, cz0, cz1, sub_f)

        pad_f = np.pad(sub_f, ((0, 1), (0, 1), (0, 1)), mode="edge")
        mn8, mx8 = _cell_min_max_8(pad_f)
        strad = (mn8 < np.float32(0.501)) & (mx8 >= np.float32(0.495))
        pad_m = np.pad(sub_m, ((0, 1), (0, 1), (0, 1)), mode="edge")
        _, m_mx8 = _cell_min_max_8(pad_m)
        erased = m_mx8 & (mx8 < np.float32(0.501))

        cell_straddle[cx0:cx1, cy0:cy1, cz0:cz1] |= strad | erased
        if cid <= 8:
            any_soft_pos[cx0:cx1, cy0:cy1, cz0:cz1] += (mx8 >= np.float32(0.495)).astype(np.uint8)

    cell_straddle |= any_soft_pos >= 2
    del any_soft_pos
    if not np.any(cell_straddle):
        return out_seg

    act_nx = np.flatnonzero(cell_straddle[i0x].any(axis=(1, 2)))
    if act_nx.size == 0:
        return out_seg
    nx_lo, nx_hi = int(act_nx[0]), int(act_nx[-1]) + 1

    for x_s in range(nx_lo, nx_hi, 32):
        x_e = min(nx_hi, x_s + 32)
        cxs = i0x[x_s:x_e]
        cx_min, cx_max = int(cxs[0]), int(i1x[x_e - 1])
        sub_cs = cell_straddle[cx_min : cx_max + 1]
        if not np.any(sub_cs):
            continue

        ay_c = np.flatnonzero(sub_cs.any(axis=(0, 2)))
        az_c = np.flatnonzero(sub_cs.any(axis=(0, 1)))
        cy_lo, cy_hi = int(ay_c[0]), int(ay_c[-1])
        cz_lo, cz_hi = int(az_c[0]), int(az_c[-1])

        ny_idx = np.flatnonzero((i0y >= cy_lo) & (i0y <= cy_hi))
        nz_idx = np.flatnonzero((i0z >= cz_lo) & (i0z <= cz_hi))
        if ny_idx.size == 0 or nz_idx.size == 0:
            continue
        y_s, y_e = int(ny_idx[0]), int(ny_idx[-1]) + 1
        z_s, z_e = int(nz_idx[0]), int(nz_idx[-1]) + 1

        cs_loc = cell_straddle[cx_min : cx_max + 1, cy_lo : cy_hi + 1, cz_lo : cz_hi + 1]
        s_z = np.take(cs_loc, i0z[z_s:z_e] - cz_lo, axis=2)
        s_yz = np.take(s_z, i0y[y_s:y_e] - cy_lo, axis=1)
        s_xyz = np.take(s_yz, cxs - cx_min, axis=0)

        out_slab = out_seg[x_s:x_e, y_s:y_e, z_s:z_e]
        s_xyz &= (out_slab != 9) & (out_slab != 10)
        bx, by, bz = np.nonzero(s_xyz)
        if bx.size == 0:
            continue

        gx, gy, gz = x_s + bx, y_s + by, z_s + bz
        x0v, x1v, wx1 = i0x[gx], i1x[gx], fx[gx]
        y0v, y1v, wy1 = i0y[gy], i1y[gy], fy[gy]
        z0v, z1v, wz1 = i0z[gz], i1z[gz], fz[gz]
        wx0 = np.float32(1.0) - wx1
        wy0 = np.float32(1.0) - wy1
        wz0 = np.float32(1.0) - wz1

        w000, w001 = wx0 * wy0 * wz0, wx0 * wy0 * wz1
        w010, w011 = wx0 * wy1 * wz0, wx0 * wy1 * wz1
        w100, w101 = wx1 * wy0 * wz0, wx1 * wy0 * wz1
        w110, w111 = wx1 * wy1 * wz0, wx1 * wy1 * wz1

        n_pts = bx.size
        best_score = np.zeros(n_pts, dtype=np.uint8)
        best_lbl = np.zeros(n_pts, dtype=np.uint8)

        for cid in soft_ids:
            if cid not in sm_fields:
                continue
            ocx0, ocx1, ocy0, ocy1, ocz0, ocz1, sf = sm_fields[cid]
            if cx_max < ocx0 or cx_min >= ocx1 or cy_hi < ocy0 or cy_lo >= ocy1 or cz_hi < ocz0 or cz_lo >= ocz1:
                continue
            in_b = (x0v >= ocx0) & (x1v < ocx1) & (y0v >= ocy0) & (y1v < ocy1) & (z0v >= ocz0) & (z1v < ocz1)
            if not np.any(in_b):
                continue
            idx_p = np.flatnonzero(in_b)
            sy_s = sf.shape[1] * sf.shape[2]
            sz_s = sf.shape[2]
            sf_flat = sf.ravel()
            lx0, lx1 = (x0v[idx_p] - ocx0) * sy_s, (x1v[idx_p] - ocx0) * sy_s
            ly0, ly1 = (y0v[idx_p] - ocy0) * sz_s, (y1v[idx_p] - ocy0) * sz_s
            lz0, lz1 = z0v[idx_p] - ocz0, z1v[idx_p] - ocz0
            val = (
                w000[idx_p] * sf_flat[lx0 + ly0 + lz0]
                + w001[idx_p] * sf_flat[lx0 + ly0 + lz1]
                + w010[idx_p] * sf_flat[lx0 + ly1 + lz0]
                + w011[idx_p] * sf_flat[lx0 + ly1 + lz1]
                + w100[idx_p] * sf_flat[lx1 + ly0 + lz0]
                + w101[idx_p] * sf_flat[lx1 + ly0 + lz1]
                + w110[idx_p] * sf_flat[lx1 + ly1 + lz0]
                + w111[idx_p] * sf_flat[lx1 + ly1 + lz1]
            )
            sc = np.rint(np.clip(val, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)).astype(np.uint8)
            win = (sc >= 128) & (sc > best_score[idx_p])
            if np.any(win):
                w_idx = idx_p[win]
                best_score[w_idx] = sc[win]
                best_lbl[w_idx] = np.uint8(cid)

        if has_tumor and tumor_id in sm_fields:
            ocx0, ocx1, ocy0, ocy1, ocz0, ocz1, sf = sm_fields[tumor_id]
            if not (cx_max < ocx0 or cx_min >= ocx1 or cy_hi < ocy0 or cy_lo >= ocy1 or cz_hi < ocz0 or cz_lo >= ocz1):
                in_b = (best_lbl == 0) & (x0v >= ocx0) & (x1v < ocx1) & (y0v >= ocy0) & (y1v < ocy1) & (z0v >= ocz0) & (z1v < ocz1)
                if np.any(in_b):
                    idx_p = np.flatnonzero(in_b)
                    sy_s = sf.shape[1] * sf.shape[2]
                    sz_s = sf.shape[2]
                    sf_flat = sf.ravel()
                    lx0, lx1 = (x0v[idx_p] - ocx0) * sy_s, (x1v[idx_p] - ocx0) * sy_s
                    ly0, ly1 = (y0v[idx_p] - ocy0) * sz_s, (y1v[idx_p] - ocy0) * sz_s
                    lz0, lz1 = z0v[idx_p] - ocz0, z1v[idx_p] - ocz0
                    val = (
                        w000[idx_p] * sf_flat[lx0 + ly0 + lz0]
                        + w001[idx_p] * sf_flat[lx0 + ly0 + lz1]
                        + w010[idx_p] * sf_flat[lx0 + ly1 + lz0]
                        + w011[idx_p] * sf_flat[lx0 + ly1 + lz1]
                        + w100[idx_p] * sf_flat[lx1 + ly0 + lz0]
                        + w101[idx_p] * sf_flat[lx1 + ly0 + lz1]
                        + w110[idx_p] * sf_flat[lx1 + ly1 + lz0]
                        + w111[idx_p] * sf_flat[lx1 + ly1 + lz1]
                    )
                    sc = np.rint(np.clip(val, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)).astype(np.uint8)
                    win = sc >= 128
                    if np.any(win):
                        best_lbl[idx_p[win]] = np.uint8(tumor_id)

        out_slab[bx, by, bz] = best_lbl

    return out_seg


def smooth_and_upsample_masks(seg_res_ras, target_shape, tumor_id=12):
    """Upsample label map keeping Trachea (9) & Bone (10) crisp and smoothing soft-tissue organs & tumor."""
    return fast_boundary_smooth_and_upsample_masks(seg_res_ras, target_shape, tumor_id=tumor_id, do_binomial=True)


def restore_preclipped_air(crop_raw, spacing_mm, slope, inter, fill_hu=-1000.0):
    """Restore -400 HU pre-clipped exterior air to `fill_hu` prior to trilinear resampling."""
    strides = [max(1, crop_raw.shape[i] // 160, int(round(0.40 / max(spacing_mm[i], 1e-4)))) for i in range(3)]
    eff_slope = slope if slope != 0.0 else 1.0
    sub_hu = np.asarray(crop_raw[::strides[0], ::strides[1], ::strides[2]], dtype=np.float32) * eff_slope + inter
    border_p10 = float(np.percentile(lateral_border_values(sub_hu), 10.0)) if sub_hu.size > 0 else -1000.0
    if not is_preclipped_air_hu(sub_hu, border_p10_hu=border_p10, wide_padded=True):
        return crop_raw, slope, inter, False
    hu = crop_raw.astype(np.float32, copy=True) * np.float32(eff_slope) + np.float32(inter)
    hu[(hu >= -415.0) & (hu <= -395.0)] = np.float32(fill_hu)
    return hu, 1.0, 0.0, True


def normalize_hu(ct_dhw, hu_windows, harmonize_air=True, soft_tissue_target_hu=45.0, max_shift_hu=25.0):
    """Harmonize air floor, anchor soft tissue toward +45 HU, and scale HU windows to [0, 1]."""
    hu = np.nan_to_num(np.asarray(ct_dhw, dtype=np.float32), copy=True, nan=-1000.0, posinf=5000.0, neginf=-1000.0)
    if harmonize_air and is_preclipped_air_hu(hu):
        hu[(hu >= -405.0) & (hu <= -398.5)] = -1000.0
    if soft_tissue_target_hu is not None and max_shift_hu > 0.0:
        soft_mask = (hu >= -60.0) & (hu <= 160.0)
        if int(np.count_nonzero(soft_mask)) >= 64:
            shift = float(np.clip(float(soft_tissue_target_hu) - float(hu[soft_mask].mean(dtype=np.float64)), -float(max_shift_hu), float(max_shift_hu)))
            gate = np.clip((hu + np.float32(350.0)) * np.float32(1.0 / 150.0), np.float32(0.0), np.float32(1.0))
            hu += gate * np.float32(shift)

    channels = []
    for lo, hi in hu_windows:
        inv_span = np.float32(1.0 / max(float(hi) - float(lo), 1e-6))
        scaled = (np.clip(hu, np.float32(lo), np.float32(hi)) - np.float32(lo)) * inv_span
        channels.append(np.ascontiguousarray(scaled, dtype=np.float32))
    return np.stack(channels, axis=0)


def predict_sliding_window(session, input_channels, num_oar_classes=12, tumor_only=False, window_slices=128, overlap=0.25, divisor=16):
    """Run 3D U-Net inference across overlapping axial sliding windows with raised-cosine blending."""
    input_name = session.get_inputs()[0].name
    c_in, num_slices, h_in, w_in = input_channels.shape
    h_pad = int(math.ceil(h_in / divisor) * divisor)
    w_pad = int(math.ceil(w_in / divisor) * divisor)

    padded = np.zeros((c_in, num_slices, h_pad, w_pad), dtype=np.float32)
    padded[:, :, :h_in, :w_in] = input_channels

    def run_window(batch_5d):
        outputs = session.run(None, {input_name: batch_5d})
        return (np.zeros_like(outputs[0]), outputs[0]) if len(outputs) == 1 else (outputs[0], outputs[1])

    # Single-pass fast path when volume fits inside one window
    d_single = int(math.ceil(num_slices / divisor) * divisor)
    if d_single <= window_slices:
        batch_in = np.zeros((1, c_in, d_single, h_pad, w_pad), dtype=np.float32)
        batch_in[0, :, :num_slices] = padded
        oar_out, tum_out = run_window(batch_in)
        organ_logits = None if tumor_only else oar_out[0, :, :num_slices, :h_in, :w_in]
        return organ_logits, np.ascontiguousarray(tum_out[0, 0, :num_slices, :h_in, :w_in], dtype=np.float32)

    # Overlapping axial sliding-window schedule
    win_d = max(divisor * 4, int(math.floor(min(256, window_slices) / divisor) * divisor))
    ov_d = 0 if overlap <= 0.0 else min(max(divisor, int(round((win_d * overlap) / divisor) * divisor)), win_d - divisor)
    step = max(divisor, win_d - ov_d)
    starts = list(range(0, max(1, num_slices - win_d + 1), step))
    if not starts or (starts[-1] + win_d) < num_slices:
        starts.append(max(0, num_slices - win_d))

    organ_logits = None if tumor_only else np.zeros((num_oar_classes, num_slices, h_in, w_in), dtype=np.float32)
    tumor_logits = np.zeros((num_slices, h_in, w_in), dtype=np.float32)
    weight_sum = np.zeros((num_slices, 1, 1), dtype=np.float32)
    win_buf = np.zeros((1, c_in, win_d, h_pad, w_pad), dtype=np.float32)

    for idx, z_start in enumerate(starts):
        z_end = min(num_slices, z_start + win_d)
        cur_d = z_end - z_start
        win_buf.fill(0.0)
        win_buf[0, :, :cur_d] = padded[:, z_start:z_end]
        oar_win, tum_win = run_window(win_buf)

        wz = np.ones(cur_d, dtype=np.float32)
        ramp = min(ov_d, cur_d // 2)
        if len(starts) > 1 and ramp > 1:
            t = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ramp, dtype=np.float32) + 0.5) / float(ramp)))
            if idx > 0:
                wz[:ramp] = t
            if idx < len(starts) - 1:
                wz[-ramp:] = t[::-1]

        w3d = wz[:, None, None]
        if organ_logits is not None:
            organ_logits[:, z_start:z_end] += oar_win[0, :, :cur_d, :h_in, :w_in] * w3d[None]
        tumor_logits[z_start:z_end] += tum_win[0, 0, :cur_d, :h_in, :w_in] * w3d
        weight_sum[z_start:z_end] += w3d

    inv_w = 1.0 / np.maximum(weight_sum, 1e-6)
    if organ_logits is not None:
        organ_logits *= inv_w[None]
    tumor_logits *= inv_w
    return organ_logits, tumor_logits


def compute_structure_stats(raw_3d, slope, inter, seg_mask_3d, voxel_spacing_mm, tumor_only=False, body_mask_3d=None):
    """Compute voxel counts, physical volumes (mm^3, cm^3), and mean HU on the native CT grid."""
    counts = np.zeros(13, dtype=np.int64)
    raw_sums = np.zeros(13, dtype=np.float64)
    body_vox = 0
    body_raw_sum = 0.0
    nz = seg_mask_3d.shape[2]
    for z0 in range(0, nz, 32):
        z1 = min(nz, z0 + 32)
        s_sl = seg_mask_3d[:, :, z0:z1]
        fg = s_sl > 0
        has_fg = bool(np.any(fg))
        b_sl = body_mask_3d[:, :, z0:z1] if body_mask_3d is not None else None
        b_cnt = int(np.count_nonzero(b_sl)) if b_sl is not None else 0
        if not has_fg and b_cnt == 0:
            continue
        v_sl = raw_3d[:, :, z0:z1]
        if has_fg:
            s_fg = s_sl[fg]
            v_fg = v_sl[fg].astype(np.float64, copy=False)
            counts[1:13] += np.bincount(s_fg, minlength=13)[1:13]
            raw_sums[1:13] += np.bincount(s_fg, weights=v_fg, minlength=13)[1:13]
        if b_cnt > 0:
            body_vox += b_cnt
            body_raw_sum += float(v_sl[b_sl].sum(dtype=np.float64))

    eff_slope = slope if slope != 0.0 else 1.0
    vox_mm3 = float(np.prod(voxel_spacing_mm))
    structure_ids = [12] if tumor_only else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]

    rows = []
    for sid in structure_ids:
        vox = int(counts[sid])
        mm3 = vox * vox_mm3
        mean_hu = (float(raw_sums[sid]) / vox) * eff_slope + inter if vox > 0 else None
        rows.append({
            "id": sid,
            "structure": STRUCTURE_NAMES[sid],
            "voxels": vox,
            "volume_mm3": mm3,
            "volume_cm3": mm3 / 1000.0,
            "mean_hu": mean_hu,
        })

    if body_mask_3d is not None:
        b_mm3 = body_vox * vox_mm3
        b_hu = (body_raw_sum / body_vox) * eff_slope + inter if body_vox > 0 else None
        rows.append({
            "id": "body",
            "structure": "Body",
            "voxels": body_vox,
            "volume_mm3": b_mm3,
            "volume_cm3": b_mm3 / 1000.0,
            "mean_hu": b_hu,
        })
    return rows


def segment_ct_volume(
    input_path,
    session,
    config,
    output_path=None,
    body_mask_path=None,
    compute_body=False,
    orientation_mode="auto",
    pose_session=None,
    body_session=None,
    compute_stats=True,
):
    """Run the 5-step 3D mouse CT pose, organ/tumor segmentation, and neural body/cradle mask pipeline on a NIfTI volume."""
    t_start = time.perf_counter()
    need_body = (body_mask_path is not None) or bool(compute_body)
    tumor_only = bool(config.get("tumor_only", False))
    tumor_id = int(config.get("tumor_label_id", 12))
    ort_threads = int(config.get("_ort_threads", 4))

    # 1. Load NIfTI, reorient to RAS, canonicalize 24-way 3D pose, and prepare unmodified view for `mouse_body_v3.onnx`
    ct_img, raw_3d, orig_slope, orig_inter, geom_affine, orig_spacing_mm = load_ct_nifti(input_path)
    raw_ras, ras_spacing_mm, from_ras = reorient_to_ras(raw_3d, geom_affine)

    pose_k = 0
    pose_conf = 1.0
    pose_method = "header"
    use_heuristic_pose = False
    if orientation_mode == "auto":
        p_sess = None if (pose_session is False) else (pose_session if pose_session is not None else load_pose_model(num_threads=ort_threads))
        if p_sess is not None:
            pred_k, pred_conf = predict_pose_24(p_sess, raw_ras, ras_spacing_mm, slope=orig_slope, inter=orig_inter)
            pose_conf = pred_conf
            if pred_conf >= 0.50:
                pose_k = pred_k
                pose_method = "posenet24"
                if pose_k != 0:
                    raw_ras = apply_inverse_orient(raw_ras, pose_k)
                    ras_spacing_mm = inverse_permute_spacing(ras_spacing_mm, pose_k)
            else:
                pose_k = 0
                use_heuristic_pose = False
                pose_method = "posenet24_lowconf_header"
        else:
            use_heuristic_pose = True
            pose_method = "heuristic"

    # Keep zero-copy unstripped RAS view for `mouse_body_v3.onnx` while feeding the exact original CT & crop to the 10-organ/tumor U-Net
    raw_ras_unstripped = raw_ras
    raw_ras, ras_spacing_mm, slope, inter, perm, k_rot90, z_flip = estimate_mouse_pose_and_mask_cradle(
        raw_ras, ras_spacing_mm, slope=orig_slope, inter=orig_inter, auto_pose=use_heuristic_pose
    )
    if perm != (0, 1, 2):
        raw_ras_unstripped = np.transpose(raw_ras_unstripped, perm)
    if k_rot90:
        raw_ras_unstripped = np.rot90(raw_ras_unstripped, k=k_rot90, axes=(0, 1))
    if z_flip:
        raw_ras_unstripped = np.flip(raw_ras_unstripped, axis=2)

    strides_cal = [max(1, raw_ras_unstripped.shape[i] // 160, int(round(0.45 / max(ras_spacing_mm[i], 1e-4)))) for i in range(3)]
    eff_orig_slope = orig_slope if orig_slope != 0.0 else 1.0
    probe_hu = (
        np.asarray(raw_ras_unstripped[::strides_cal[0], ::strides_cal[1], ::strides_cal[2]], dtype=np.float32) * np.float32(eff_orig_slope)
        + np.float32(orig_inter)
    )
    probe_b10 = float(np.percentile(lateral_border_values(probe_hu), 10.0)) if probe_hu.size > 0 else -1000.0
    is_cal_hu = bool((probe_b10 < -350.0) or is_preclipped_air_hu(probe_hu, border_p10_hu=probe_b10, wide_padded=True))
    del probe_hu

    b_sess = None if (body_session is False) else (body_session if body_session is not None else load_body_model(num_threads=ort_threads))
    full_ras_body = None
    body_hw_info = None
    coarse_body_info = None
    body_method = "heuristic"
    body_ort_seconds = 0.0
    if b_sess is not None and is_cal_hu:
        t_b0 = time.perf_counter()
        if need_body:
            pred_body, pred_hw_info = predict_body_mask_v3_onnx(
                b_sess, raw_ras_unstripped, ras_spacing_mm, slope=orig_slope, inter=orig_inter, return_hw_info=True
            )
            body_ort_seconds = time.perf_counter() - t_b0
            if np.any(pred_body):
                full_ras_body = pred_body
                body_hw_info = pred_hw_info
                body_method = "mouse_body_v3"
        else:
            body_96, rod_96, b_bbox = predict_body_coarse_96_only(
                b_sess, raw_ras_unstripped, ras_spacing_mm, slope=orig_slope, inter=orig_inter
            )
            body_ort_seconds = time.perf_counter() - t_b0
            if np.any(body_96):
                coarse_body_info = (body_96, rod_96, b_bbox)
                body_method = "mouse_body_v3_coarse96"
    del raw_ras_unstripped

    # 2. Exact original unstripped bounding-box crop and 0.20 mm resampling for the 10-organ / tumor 3D U-Net
    x0, x1, y0, y1, z0, z1 = find_mouse_bounding_box(raw_ras, ras_spacing_mm, slope=slope, inter=inter)
    crop_raw = raw_ras[x0:x1, y0:y1, z0:z1]
    target_sp = config.get("target_spacing_mm", [0.2, 0.2, 0.2])
    res_shape = tuple(
        int(dim) if abs(sp_in - sp_tgt) / max(sp_tgt, 1e-6) <= 0.03 else max(1, int(round(dim * sp_in / sp_tgt)))
        for dim, sp_in, sp_tgt in zip(crop_raw.shape, ras_spacing_mm, target_sp)
    )
    eff_spacing = tuple(crop_raw.shape[i] * ras_spacing_mm[i] / max(res_shape[i], 1) for i in range(3))

    if config.get("harmonize_air_floor", True):
        crop_net, net_slope, net_inter, did_net_harm = restore_preclipped_air(crop_raw, ras_spacing_mm, slope, inter, fill_hu=-1000.0)
    else:
        crop_net, net_slope, net_inter, did_net_harm = crop_raw, slope, inter, False

    body_hu_ras = None
    did_body_harm = False
    if need_body and full_ras_body is None:
        ct_res_ras = resample_volume(crop_net, res_shape, slope=net_slope, inter=net_inter)
        crop_b, b_slope, b_inter, did_body_harm = restore_preclipped_air(crop_raw, ras_spacing_mm, slope, inter, fill_hu=-650.0)
        body_hu_ras = resample_volume(crop_b, res_shape, slope=b_slope, inter=b_inter) if did_body_harm else ct_res_ras.copy()
        ct_dhw = np.ascontiguousarray(np.transpose(ct_res_ras, (2, 0, 1)), dtype=np.float32)
        del ct_res_ras
    elif min(ras_spacing_mm) < 0.12:
        ct_dhw = fast_resample_volume_to_dhw(crop_net, res_shape, slope=net_slope, inter=net_inter)
    else:
        ct_res_ras = resample_volume(crop_net, res_shape, slope=net_slope, inter=net_inter)
        ct_dhw = np.ascontiguousarray(np.transpose(ct_res_ras, (2, 0, 1)), dtype=np.float32)
        del ct_res_ras

    # 3. Normalize HU windows in (Z, X, Y) order for the 3D U-Net
    input_channels = normalize_hu(
        ct_dhw,
        hu_windows=config["hu_windows"],
        harmonize_air=bool(config.get("harmonize_air_floor", True)),
        soft_tissue_target_hu=config.get("soft_tissue_calib_target_hu", 45.0),
        max_shift_hu=float(config.get("soft_tissue_max_shift_hu", 25.0)),
    )
    if input_channels.shape[0] != int(config["in_channels"]):
        input_channels = np.repeat(input_channels[:1], int(config["in_channels"]), axis=0)

    # 4. Run 3D U-Net inference across overlapping axial sliding windows
    t_ort = time.perf_counter()
    organ_logits, tumor_logits = predict_sliding_window(
        session,
        input_channels,
        num_oar_classes=int(config["num_oar_classes"]),
        tumor_only=tumor_only,
        window_slices=int(config.get("window_slices", 128)),
        overlap=float(config.get("window_overlap", 0.25)),
        divisor=int(config.get("spatial_divisor", 16)),
    )
    ort_seconds = time.perf_counter() - t_ort
    del input_channels

    # 5. Clean connected components and map back to the original CT voxel grid
    tumor_mask_dhw, tumor_probs_dhw = clean_tumor_mask(tumor_logits, eff_spacing, ct_dhw, config)
    del tumor_logits
    if tumor_only:
        seg_dhw = np.where(tumor_mask_dhw, np.uint8(tumor_id), np.uint8(0))
    else:
        organ_mask_dhw, organ_max_prob_dhw = finalize_organ_predictions(organ_logits, config, ct_hu_dhw=ct_dhw)
        del organ_logits
        organ_mask_dhw = clean_organ_masks(organ_mask_dhw, (eff_spacing[2], eff_spacing[0], eff_spacing[1]), ct_dhw)
        seg_dhw = resolve_organ_tumor_overlap(organ_mask_dhw, organ_max_prob_dhw, tumor_mask_dhw, tumor_probs_dhw, tumor_id=tumor_id)
    del ct_dhw, tumor_probs_dhw

    seg_res_ras = np.ascontiguousarray(np.transpose(seg_dhw, (1, 2, 0)))
    del seg_dhw
    if coarse_body_info is not None:
        body_96, rod_96, (bx0, bx1, by0, by1, bz0, bz1) = coarse_body_info
        b_d1 = _dilate6_bool(body_96, iters=1)
        rx, ry, rz = seg_res_ras.shape
        gx = x0 + (np.arange(rx, dtype=np.float32) + 0.5) * (crop_raw.shape[0] / float(rx))
        gy = y0 + (np.arange(ry, dtype=np.float32) + 0.5) * (crop_raw.shape[1] / float(ry))
        gz = z0 + (np.arange(rz, dtype=np.float32) + 0.5) * (crop_raw.shape[2] / float(rz))
        in_box_res = (
            ((gx >= bx0) & (gx < bx1))[:, None, None]
            & ((gy >= by0) & (gy < by1))[None, :, None]
            & ((gz >= bz0) & (gz < bz1))[None, None, :]
        )
        ix96 = np.clip(((gx - bx0) * (body_96.shape[0] / max(bx1 - bx0, 1.0))).astype(np.int32), 0, body_96.shape[0] - 1)
        iy96 = np.clip(((gy - by0) * (body_96.shape[1] / max(by1 - by0, 1.0))).astype(np.int32), 0, body_96.shape[1] - 1)
        iz96 = np.clip(((gz - bz0) * (body_96.shape[2] / max(bz1 - bz0, 1.0))).astype(np.int32), 0, body_96.shape[2] - 1)
        b0_res = body_96[ix96[:, None, None], iy96[None, :, None], iz96[None, None, :]] & in_box_res
        bd1_res = b_d1[ix96[:, None, None], iy96[None, :, None], iz96[None, None, :]] & in_box_res
        drop_soft = (seg_res_ras >= 1) & (seg_res_ras <= 9) & (~bd1_res)
        if np.any(drop_soft):
            seg_res_ras[drop_soft] = 0
            if not tumor_only:
                keep_largest_components(seg_res_ras, exclude_labels=(tumor_id,))
        ext_bone_res = (seg_res_ras == 10) & (~b0_res)
        if np.any(ext_bone_res):
            if np.any(rod_96):
                r_res = rod_96[ix96[:, None, None], iy96[None, :, None], iz96[None, None, :]]
                seg_res_ras[ext_bone_res & ((~in_box_res) | r_res)] = 0
            else:
                seg_res_ras[ext_bone_res & (~in_box_res)] = 0
        tum_res = seg_res_ras == tumor_id
        if np.any(tum_res & (~b0_res)):
            lbl_t, n_t = ndimage.label(tum_res, structure=_CONN6)
            if n_t > 0:
                valid_t = np.unique(lbl_t[bd1_res & (lbl_t > 0)])
                drop_t = (lbl_t > 0) & (~np.isin(lbl_t, valid_t))
                if np.any(drop_t):
                    seg_res_ras[drop_t] = 0

    full_ras_seg = np.zeros(raw_ras.shape, dtype=np.uint8)
    full_ras_seg[x0:x1, y0:y1, z0:z1] = fast_boundary_smooth_and_upsample_masks(
        seg_res_ras, crop_raw.shape, tumor_id=tumor_id
     )

    if full_ras_body is not None:
        fast_apply_native_body_filter_v3(
            full_ras_seg, full_ras_body, body_hw_info, (x0, x1, y0, y1, z0, z1), tumor_id=tumor_id
        )

    def invert_to_input_grid(arr_ras):
        out = arr_ras
        if z_flip:
            out = np.flip(out, axis=2)
        if k_rot90:
            out = np.rot90(out, k=(-k_rot90) % 4, axes=(0, 1))
        if perm != (0, 1, 2):
            out = np.transpose(out, tuple(int(i) for i in np.argsort(perm)))
        if pose_k != 0:
            out = apply_orient(out, pose_k)
        return nib.orientations.apply_orientation(out, from_ras)

    seg_native_3d = invert_to_input_grid(full_ras_seg)

    body_native_3d = None
    if need_body:
        if full_ras_body is not None:
            body_native_3d = invert_to_input_grid(full_ras_body)
        elif body_hu_ras is not None:
            strides = [max(1, raw_ras.shape[i] // 160, int(round(0.40 / max(ras_spacing_mm[i], 1e-4)))) for i in range(3)]
            border_vals = lateral_border_values(raw_ras[::strides[0], ::strides[1], ::strides[2]])
            is_cal_fb = bool((float(np.percentile(border_vals, 10.0)) * slope + inter) < -350.0) if border_vals.size > 0 else True
            body_res_ras = compute_body_mask(
                body_hu_ras,
                seg_res_ras,
                eff_spacing,
                is_calibrated_hu=is_cal_fb,
                pre_harmonized_air=bool(did_net_harm or did_body_harm),
            )
            full_fb = np.zeros(raw_ras.shape, dtype=bool)
            full_fb[x0:x1, y0:y1, z0:z1] = smooth_and_upsample_binary(body_res_ras, crop_raw.shape)
            body_native_3d = invert_to_input_grid(full_fb) | (seg_native_3d > 0)

    if output_path is not None:
        save_nifti_mask(seg_native_3d, ct_img, output_path)
    if body_mask_path is not None and body_native_3d is not None:
        save_nifti_mask(body_native_3d, ct_img, body_mask_path)

    stats = (
        compute_structure_stats(
            raw_3d,
            orig_slope,
            orig_inter,
            seg_native_3d,
            orig_spacing_mm,
            tumor_only=tumor_only,
            body_mask_3d=body_native_3d if need_body else None,
        )
        if compute_stats
        else []
    )
    pose_spec = ORIENTATIONS_24[pose_k]
    return {
        "input_path": str(input_path),
        "output_path": str(output_path) if output_path is not None else None,
        "body_mask_path": str(body_mask_path) if body_mask_path is not None else None,
        "body_method": body_method,
        "pose": {
            "method": pose_method,
            "pose_id": int(pose_k),
            "confidence": round(float(pose_conf), 4),
            "perm": list(pose_spec["perm"]) if pose_method.startswith("posenet24") else list(perm),
            "flips": list(pose_spec["flips"]) if pose_method.startswith("posenet24") else [1, 1, -1 if z_flip else 1],
            "k_rot90": int(k_rot90),
            "z_flip": bool(z_flip),
        },
        "total_seconds": time.perf_counter() - t_start,
        "ort_seconds": ort_seconds + body_ort_seconds,
        "stats": stats,
    }
