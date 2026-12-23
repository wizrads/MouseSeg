"""24-way right-handed 3D pose canonicalization (SO(3) octahedral group, det = +1) on a 48x48x48 CT cube."""

from itertools import permutations, product
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import ndimage


CUBE_SIZE = 48
POSE_HU_WINDOWS = ((-1000.0, 3000.0), (-900.0, 400.0))
DEFAULT_POSE_ONNX = Path(__file__).resolve().parent.parent / "models" / "mouse_pose_24.onnx"
_CACHED_POSE_SESSIONS = {}


def _build_orientations_24():
    """Enumerate all 24 right-handed 3D axis permutations and sign flips (id 0 = canonical RAS identity)."""
    entries = []
    for perm in permutations((0, 1, 2)):
        p_mat = np.zeros((3, 3), dtype=np.int64)
        for out_a, in_a in enumerate(perm):
            p_mat[out_a, in_a] = 1
        perm_det = int(round(float(np.linalg.det(p_mat))))

        for flips in product((1, -1), repeat=3):
            if perm_det * flips[0] * flips[1] * flips[2] != 1:
                continue
            r_mat = np.zeros((3, 3), dtype=np.int64)
            for out_a, in_a in enumerate(perm):
                r_mat[out_a, in_a] = flips[out_a]
            entries.append({
                "perm": perm,
                "flips": flips,
                "inv_perm": tuple(int(i) for i in np.argsort(perm)),
                "matrix": r_mat,
            })

    entries.sort(
        key=lambda e: (
            0 if (e["perm"] == (0, 1, 2) and e["flips"] == (1, 1, 1)) else 1,
            e["perm"],
            tuple(-f for f in e["flips"]),
        )
    )
    for idx, item in enumerate(entries):
        item["id"] = idx
    return tuple(entries)


ORIENTATIONS_24 = _build_orientations_24()
_OCTAHEDRON_3D = np.abs(np.mgrid[-1:2, -1:2, -1:2]).sum(axis=0) <= 1


def apply_orient(vol, k):
    """Apply right-handed 3D orientation `k in 0..23` to a 3D (X,Y,Z) or 4D (C,X,Y,Z) NumPy array."""
    k = int(k)
    if not (0 <= k < 24):
        raise ValueError(f"Orientation index k must be in 0..23, got {k}")
    if k == 0:
        return vol
    spec = ORIENTATIONS_24[k]
    perm, flips = spec["perm"], spec["flips"]
    if vol.ndim == 3:
        out = np.transpose(vol, perm)
        flip_axes = tuple(i for i in range(3) if flips[i] < 0)
    elif vol.ndim == 4:
        out = np.transpose(vol, (0, perm[0] + 1, perm[1] + 1, perm[2] + 1))
        flip_axes = tuple(i + 1 for i in range(3) if flips[i] < 0)
    else:
        raise ValueError(f"apply_orient expects a 3D or 4D array, got shape {vol.shape}")
    if flip_axes:
        out = np.flip(out, axis=flip_axes)
    return out


def apply_inverse_orient(vol, k):
    """Invert right-handed 3D orientation `k in 0..23` back to canonical RAS (`id = 0`)."""
    k = int(k)
    if not (0 <= k < 24):
        raise ValueError(f"Orientation index k must be in 0..23, got {k}")
    if k == 0:
        return vol
    spec = ORIENTATIONS_24[k]
    flips, inv_perm = spec["flips"], spec["inv_perm"]
    if vol.ndim == 3:
        flip_axes = tuple(i for i in range(3) if flips[i] < 0)
        out = np.flip(vol, axis=flip_axes) if flip_axes else vol
        return np.transpose(out, inv_perm)
    if vol.ndim == 4:
        flip_axes = tuple(i + 1 for i in range(3) if flips[i] < 0)
        out = np.flip(vol, axis=flip_axes) if flip_axes else vol
        return np.transpose(out, (0, inv_perm[0] + 1, inv_perm[1] + 1, inv_perm[2] + 1))
    raise ValueError(f"apply_inverse_orient expects a 3D or 4D array, got shape {vol.shape}")


def permute_spacing(spacing_mm, k):
    """Permute `(sx, sy, sz)` voxel spacing forward according to orientation `k`."""
    perm = ORIENTATIONS_24[int(k)]["perm"]
    return tuple(float(spacing_mm[p]) for p in perm)


def inverse_permute_spacing(spacing_mm, k):
    """Permute `(sx, sy, sz)` voxel spacing inversely back to canonical RAS for orientation `k`."""
    inv_perm = ORIENTATIONS_24[int(k)]["inv_perm"]
    return tuple(float(spacing_mm[p]) for p in inv_perm)


def _box_projection_weights(in_len, sp_mm, center_idx, target_fov_mm, out_len=CUBE_SIZE):
    """Build exact 1D anti-aliased box-integration matrix W of shape `(out_len, in_len)` + air fill weights."""
    step_mm = float(target_fov_mm) / float(out_len)
    u = np.arange(out_len, dtype=np.float64)
    bin_lo = center_idx + 0.5 + ((u - 0.5 * out_len) * step_mm) / float(sp_mm)
    bin_hi = center_idx + 0.5 + ((u + 1.0 - 0.5 * out_len) * step_mm) / float(sp_mm)
    bin_width = np.maximum(bin_hi - bin_lo, 1e-6)

    j = np.arange(in_len, dtype=np.float64)[None, :]
    overlap = np.maximum(0.0, np.minimum(bin_hi[:, None], j + 1.0) - np.maximum(bin_lo[:, None], j))
    w = (overlap / bin_width[:, None]).astype(np.float32)
    air_w = np.clip(1.0 - w.sum(axis=1), 0.0, 1.0).astype(np.float32)
    return w, air_w


def _resample_box_3d(vol_3d, weights_xyz, out_shapes_xyz, fill_air=True):
    """Separable 3D anti-aliased box-projection resampling with optional -1000 HU exterior air fill."""
    cur = np.asarray(vol_3d, dtype=np.float32)
    cur_dims = [cur.shape[0], cur.shape[1], cur.shape[2]]
    for axis in sorted(range(3), key=lambda a: cur_dims[a] / max(out_shapes_xyz[a], 1), reverse=True):
        out_len = int(out_shapes_xyz[axis])
        w, air_w = weights_xyz[axis]
        if axis == 0:
            cur = (w @ cur.reshape(cur.shape[0], -1)).reshape(out_len, cur.shape[1], cur.shape[2])
            if fill_air and np.any(air_w > 0):
                cur += (air_w * np.float32(-1000.0))[:, None, None]
        elif axis == 1:
            cur = np.matmul(w, cur)
            if fill_air and np.any(air_w > 0):
                cur += (air_w * np.float32(-1000.0))[None, :, None]
        else:
            cur = (cur.reshape(-1, cur.shape[2]) @ np.ascontiguousarray(w.T)).reshape(cur.shape[0], cur.shape[1], out_len)
            if fill_air and np.any(air_w > 0):
                cur += (air_w * np.float32(-1000.0))[None, None, :]
        cur_dims[axis] = out_len
    return cur


def preprocess_hu_to_cube48(raw_3d, spacing_mm, slope=1.0, inter=0.0):
    """Orientation-symmetric (SO(3)-equivariant) preprocessing of a 3D CT volume into `[2, 48, 48, 48]`."""
    if raw_3d.ndim != 3:
        raise ValueError(f"Expected 3D CT array, got shape {raw_3d.shape}")
    sp = tuple(float(s) for s in spacing_mm)
    if len(sp) != 3 or any((not math.isfinite(s)) or s <= 0.0 for s in sp):
        raise ValueError(f"Invalid spacing_mm: {spacing_mm}")

    # 1. Centered odd-integer pre-striding down to <= 0.35 mm (exact SO(3) symmetry across all 24 rotations/flips),
    #    followed by anti-aliased ~0.80 mm box projection for air check, cradle stripping, and tight mouse bbox.
    pre_strides = tuple(5 if s < 0.06 else (3 if s < 0.14 else 1) for s in sp)
    if pre_strides != (1, 1, 1):
        slices = []
        eff_sp = []
        for i, st in enumerate(pre_strides):
            n = raw_3d.shape[i]
            count = max(1, (n + st - 1) // st)
            span = (count - 1) * st
            if (n - 1 - span) % 2 == 1 and count > 1:
                count -= 1
                span = (count - 1) * st
            start = (n - 1 - span) // 2
            slices.append(slice(start, start + span + 1, st))
            eff_sp.append(sp[i] * st)
        sub_in = raw_3d[slices[0], slices[1], slices[2]]
        sp_in = tuple(eff_sp)
    else:
        sub_in = raw_3d
        sp_in = sp

    coarse_shape = tuple(max(8, int(round(sub_in.shape[i] * sp_in[i] / 0.80))) for i in range(3))
    coarse_sp = tuple((sub_in.shape[i] * sp_in[i]) / float(coarse_shape[i]) for i in range(3))
    coarse_weights = [
        _box_projection_weights(sub_in.shape[i], sp_in[i], 0.5 * (sub_in.shape[i] - 1.0), sub_in.shape[i] * sp_in[i], out_len=coarse_shape[i])
        for i in range(3)
    ]
    sub = _resample_box_3d(sub_in, coarse_weights, coarse_shape, fill_air=False)
    eff_slope = float(slope) if (slope is not None and math.isfinite(slope) and float(slope) != 0.0) else 1.0
    eff_inter = float(inter) if (inter is not None and math.isfinite(inter)) else 0.0
    if eff_slope != 1.0 or eff_inter != 0.0:
        sub = sub * np.float32(eff_slope) + np.float32(eff_inter)
    if not np.isfinite(sub).all():
        raise ValueError("Non-finite HU values encountered during pose preprocessing")

    # Symmetric 6-face border check for -400 HU pre-clipped exterior air or uncalibrated raw counts
    faces = np.concatenate([
        sub[0, :, :].ravel(), sub[-1, :, :].ravel(),
        sub[:, 0, :].ravel(), sub[:, -1, :].ravel(),
        sub[:, :, 0].ravel(), sub[:, :, -1].ravel(),
    ])
    near_400 = float(np.mean((sub >= -420.0) & (sub <= -390.0)))
    face_p10 = float(np.percentile(faces, 10.0)) if faces.size > 0 else -1000.0
    if (face_p10 >= -425.0) and (near_400 >= 0.15):
        sub[(sub >= -420.0) & (sub <= -390.0)] = -1000.0
    elif face_p10 >= -350.0:
        p05, p995 = np.percentile(sub, [5.0, 99.5])
        if p995 - p05 > 1e-3:
            sub = np.float32(-1000.0) + (sub - np.float32(p05)) * np.float32(2800.0 / float(p995 - p05))

    # Largest 6-connected soft-tissue body component (strips detached composite cradles in any 3D orientation)
    soft = (sub > -300.0) & (sub < 350.0)
    opened = ndimage.binary_opening(soft, structure=_OCTAHEDRON_3D)
    if int(np.count_nonzero(opened)) < 64:
        opened = soft
    lbl, n_cc = ndimage.label(opened, structure=_OCTAHEDRON_3D)
    if n_cc > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        mouse_cc = lbl == int(np.argmax(counts))
        mouse_env = ndimage.distance_transform_edt(~mouse_cc, sampling=coarse_sp) <= 3.5
        sub[~mouse_env] = -1000.0
        fg = (sub > -550.0) & mouse_env
    else:
        fg = sub > -550.0

    if not np.any(fg):
        fg = np.ones_like(sub, dtype=bool)

    coords = np.nonzero(fg)
    bounds = []
    for i in range(3):
        pad_vox = int(math.ceil(2.0 / coarse_sp[i]))
        bounds.append((max(0, int(coords[i].min()) - pad_vox), min(sub.shape[i], int(coords[i].max()) + 1 + pad_vox)))
    (x0, x1), (y0, y1), (z0, z1) = bounds
    crop = sub[x0:x1, y0:y1, z0:z1]

    # 2. Isotropic-padded 48x48x48 cubic resampling (centered, aspect-ratio preserving)
    target_fov_mm = max(max(crop.shape[i] * coarse_sp[i] for i in range(3)), 12.0)
    cube_weights = [
        _box_projection_weights(crop.shape[i], coarse_sp[i], 0.5 * (crop.shape[i] - 1.0), target_fov_mm, out_len=CUBE_SIZE)
        for i in range(3)
    ]
    cube_hu = _resample_box_3d(crop, cube_weights, (CUBE_SIZE, CUBE_SIZE, CUBE_SIZE), fill_air=True)

    channels = []
    for lo, hi in POSE_HU_WINDOWS:
        inv_span = np.float32(1.0 / (hi - lo))
        ch = (np.clip(cube_hu, np.float32(lo), np.float32(hi)) - np.float32(lo)) * inv_span
        channels.append(np.ascontiguousarray(ch, dtype=np.float32))
    return np.stack(channels, axis=0)


def load_pose_model(onnx_path=None, num_threads=4):
    """Load `mouse_pose_24.onnx` on CPU, caching by `(resolved_path, num_threads)`."""
    path = Path(onnx_path) if onnx_path is not None else DEFAULT_POSE_ONNX
    if not path.is_file():
        return None
    key = (str(path.resolve()), int(num_threads))
    if key in _CACHED_POSE_SESSIONS:
        return _CACHED_POSE_SESSIONS[key]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(num_threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    _CACHED_POSE_SESSIONS[key] = session
    return session


def predict_pose_24(pose_session, raw_ras, spacing_mm, slope=1.0, inter=0.0):
    """Predict `(pose_id, confidence)` in `0..23` for a RAS-reoriented 3D CT array."""
    cube48 = preprocess_hu_to_cube48(raw_ras, spacing_mm, slope=slope, inter=inter)
    input_name = pose_session.get_inputs()[0].name
    logits = np.asarray(pose_session.run(None, {input_name: cube48[None]})[0][0], dtype=np.float64)
    if logits.shape != (24,) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid pose_logits output from mouse_pose_24.onnx: shape={logits.shape}")
    shifted = logits - float(np.max(logits))
    probs = np.exp(shifted)
    probs /= float(np.sum(probs))
    pose_id = int(np.argmax(probs))
    return pose_id, float(probs[pose_id])
