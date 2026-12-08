"""Geometry interchange helpers for editing FlaRe primitives as PLY meshes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement


SIDES = 8
CHI_SQUARED_RADIUS = 11.3449


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Exact rotation part of the historical qs2M helper."""
    a, b, c, d = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    s_val = 2.0 / (aa + bb + cc + dd)
    bs, cs, ds = b * s_val, c * s_val, d * s_val
    ab, ac, ad = a * bs, a * cs, a * ds
    bb, bc, bd = bb * s_val, b * cs, b * ds
    cc, cd, dd = cc * s_val, c * ds, dd * s_val

    q11, q12, q13 = 1.0 - cc - dd, bc - ad, bd + ac
    q21, q22, q23 = bc + ad, 1.0 - bb - dd, cd - ab
    q31, q32, q33 = bd - ac, cd + ab, 1.0 - bb - cc
    u = torch.cat((q11, q21, q31), 1).unsqueeze(2)
    v = torch.cat((q12, q22, q32), 1).unsqueeze(2)
    n = torch.cat((q13, q23, q33), 1).unsqueeze(2)
    return torch.cat((u, v, n), 2)


def qs2matrix(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Exact historical qs2M(q, s), including column-wise scaling."""
    return quaternion_to_matrix(q) * s.unsqueeze(1)


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """Batch version of the Davenport/SVD conversion used in the edit snippet."""
    qxx, qxy, qxz = matrix[:, 0:1, 0:1], matrix[:, 0:1, 1:2], matrix[:, 0:1, 2:3]
    qyx, qyy, qyz = matrix[:, 1:2, 0:1], matrix[:, 1:2, 1:2], matrix[:, 1:2, 2:3]
    qzx, qzy, qzz = matrix[:, 2:3, 0:1], matrix[:, 2:3, 1:2], matrix[:, 2:3, 2:3]
    rows = (
        torch.cat((qxx - qyy - qzz, qyx + qxy, qzx + qxz, qzy - qyz), 2),
        torch.cat((qyx + qxy, qyy - qxx - qzz, qzy + qyz, qxz - qzx), 2),
        torch.cat((qzx + qxz, qzy + qyz, qzz - qxx - qyy, qyx - qxy), 2),
        torch.cat((qzy - qyz, qxz - qzx, qyx - qxy, qxx + qyy + qzz), 2),
    )
    vectors, _, _ = torch.linalg.svd(torch.cat(rows, 1))
    xyzw = vectors[:, :, 0]
    return torch.cat((xyzw[:, 3:4], xyzw[:, :3]), 1).contiguous()


def opacity_scale(a: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Return the renderer's opacity/kappa-dependent radial scale."""
    kappa = 1.0 + torch.nn.functional.softplus(k)
    opacity = torch.sigmoid(a).clamp_min(torch.finfo(a.dtype).tiny)
    power = torch.clamp(kappa * (CHI_SQUARED_RADIUS + 2.0 * torch.log(opacity)), min=0.0)
    return power.pow(1.0 / (2.0 * kappa))


def primitives_to_vertices(
    m: torch.Tensor, s: torch.Tensor, q: torch.Tensor, a: torch.Tensor, k: torch.Tensor
) -> torch.Tensor:
    """Generate the eight-point editing proxy."""
    angles = torch.arange(SIDES, dtype=m.dtype, device=m.device) * (2.0 * torch.pi / SIDES)
    circle = torch.stack((torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)), 1)
    s_clamping = opacity_scale(a, k)
    # The editing proxy uses the radius sqrt(Delta-s) * exp(s); export and
    # import share this convention, so edited PLY files round-trip exactly.
    s_transformed = torch.sqrt(s_clamping) * torch.exp(s)
    s_expanded = torch.cat(
        (s_transformed, torch.zeros_like(s_transformed[:, :1])), 1
    )
    matrix = qs2matrix(q, s_expanded)
    x = circle.unsqueeze(0).repeat(m.shape[0], 1, 1).unsqueeze(3)
    return (matrix.unsqueeze(1) @ x).squeeze(3) + m.unsqueeze(1)


APPEARANCE_FRAME_SIZE = 16


def identity_appearance_frames(count: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Per-primitive appearance correction that leaves the renderer unchanged: A = I, R = I."""
    frames = torch.zeros((count, APPEARANCE_FRAME_SIZE), dtype=dtype, device=device)
    frames[:, 0] = frames[:, 3] = 1.0  # A = [[1, 0], [0, 1]]
    frames[:, 4] = frames[:, 9] = frames[:, 14] = 1.0  # R = I (row-major, rows at 4:7, 8:11, 12:15, last column padding)
    return frames


def vertices_to_primitives(
    vertices: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    fallback_s: torch.Tensor | None = None,
    fallback_q: torch.Tensor | None = None,
    reference_q: torch.Tensor | None = None,
    return_appearance: bool = False,
    piecewise: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Fit edited eight-vertex polygons back to FlaRe m, log-scales and q.

    Paper (mesh modification): the center is the polygon centroid, the SVD of the
    centered vertices gives the tangent frame (a plane fit when the edit breaks
    coplanarity), and the planar scales are the extents of the projected vertices
    divided by the proxy radius factor. With ``return_appearance`` the fit also
    returns a per-primitive appearance correction of ``APPEARANCE_FRAME_SIZE``
    floats, consumed by the renderer through ``SetAppearanceCorrection``:

    * ``[0:4]`` the 2x2 matrix ``A`` (row-major) mapping local coordinates of the
      refitted orthogonal frame back to the original texture coordinates. Under
      shear the deformed corners are no longer a scaled circle in the new frame;
      ``A`` is the least-squares linear map from the deformed corner coordinates
      to the canonical corner coordinates, so the LUT encoding and the color
      decoding see the learned appearance at the deformed position.
    * ``[4:16]`` a 3x3 rotation (row-major, three rows padded to four floats)
      applied to the view direction before the view encoding: ``R_orig R_new^T``
      when ``reference_q`` (the quaternions before the edit) is given, identity
      otherwise. It keeps the learned view-dependent appearance attached to the
      primitive when the edit rotates it.

    With ``piecewise`` (requires ``return_appearance``) the fit additionally returns
    a piecewise-affine map for deformations that are not affine inside one primitive
    (e.g. a cage boundary bending a large primitive): ``[N, 32]`` = for each of the 8
    wedges (centroid, corner j, corner j + 1) of the deformed polygon the inverse of
    [p_j p_{j+1}] (row-major), consumed by ``SetPiecewiseCorrection``. The renderer
    maps every hit to the original coordinates of its wedge and uses the result for
    the texture and for the footprint, so the primitive follows its deformed corners
    exactly; A is then not used. The log-scales are enlarged where the deformed
    corners leave the refitted proxy octagon, so the ray tracer still finds every hit
    (unchanged for affine edits).
    """
    if vertices.ndim != 3 or vertices.shape[1:] != (SIDES, 3):
        raise ValueError(f"Expected [N, {SIDES}, 3] vertices, got {tuple(vertices.shape)}")
    mean = vertices.mean(1, keepdim=True)
    centered = vertices - mean

    covariance = centered.transpose(1, 2) @ centered
    covariance = covariance / SIDES
    basis, _, _ = torch.linalg.svd(covariance)
    basis_u, basis_v = basis[:, :, 0], basis[:, :, 1]
    plane_normal = torch.cross(basis_u, basis_v, dim=1)

    # SVD axes have arbitrary signs and may be swapped. Align them with the
    # corresponding canonical proxy corners so an unchanged edit preserves the
    # learned local radiance-field frame while retaining the SVD geometry fit.
    texture_u = centered[:, 0]
    texture_v = centered[:, SIDES // 4]
    texture_u = texture_u - plane_normal * (texture_u * plane_normal).sum(1, keepdim=True)
    texture_v = texture_v - plane_normal * (texture_v * plane_normal).sum(1, keepdim=True)
    tiny = torch.finfo(vertices.dtype).tiny
    texture_u = texture_u / torch.linalg.vector_norm(texture_u, dim=1, keepdim=True).clamp_min(tiny)
    texture_v = texture_v / torch.linalg.vector_norm(texture_v, dim=1, keepdim=True).clamp_min(tiny)
    direct_score = (basis_u * texture_u).sum(1).abs() + (basis_v * texture_v).sum(1).abs()
    swapped_score = (basis_v * texture_u).sum(1).abs() + (basis_u * texture_v).sum(1).abs()
    swap = (swapped_score > direct_score).unsqueeze(1)
    u = torch.where(swap, basis_v, basis_u)
    v = torch.where(swap, basis_u, basis_v)
    u = torch.where((u * texture_u).sum(1, keepdim=True) < 0, -u, u)
    v = torch.where((v * texture_v).sum(1, keepdim=True) < 0, -v, v)
    normal = torch.cross(u, v, dim=1)
    rotation = torch.stack((u, v, normal), 2)

    u_projection = (centered * u.unsqueeze(1)).sum(2)  # [N, SIDES]
    v_projection = (centered * v.unsqueeze(1)).sum(2)
    u_extent = u_projection.abs().max(1, keepdim=True)[0]
    v_extent = v_projection.abs().max(1, keepdim=True)[0]

    # Inverse of the sqrt(Delta-s) radius convention of primitives_to_vertices().
    divisor = torch.sqrt(opacity_scale(a, k))
    extents = torch.cat((u_extent, v_extent), 1)
    invalid = (divisor <= 0).squeeze(1) | (extents <= 0).any(1)
    if torch.any(invalid) and (fallback_s is None or fallback_q is None):
        count = int(invalid.sum().item())
        raise ValueError(f"Cannot recover {count} clipped or collapsed primitive(s)")
    scales = extents / divisor.clamp_min(torch.finfo(vertices.dtype).tiny)
    log_scales = torch.log(scales.clamp_min(torch.finfo(vertices.dtype).tiny))
    quaternion = matrix_to_quaternion(rotation)
    if torch.any(invalid):
        log_scales[invalid] = fallback_s[invalid]
        quaternion[invalid] = fallback_q[invalid]
    m, log_scales, quaternion = mean[:, 0].contiguous(), log_scales.contiguous(), quaternion.contiguous()
    if not return_appearance:
        return m, log_scales, quaternion

    # Texture correction A: the renderer evaluates the local coordinates
    # p = diag(1/s_new) R_new^T (P - m_new); for the deformed corners these are
    # p_j = (u_j / u_extent, v_j / v_extent) (the sqrt(Delta-s) factor cancels).
    # Before the edit the same corners had the canonical coordinates
    # c_j = (cos, sin)(2 pi j / SIDES). A = argmin sum_j |A p_j - c_j|^2.
    angles = torch.arange(SIDES, dtype=vertices.dtype, device=vertices.device) * (2.0 * torch.pi / SIDES)
    canonical = torch.stack((torch.cos(angles), torch.sin(angles)), 1)  # [SIDES, 2]
    local = torch.stack((u_projection / u_extent.clamp_min(tiny), v_projection / v_extent.clamp_min(tiny)), 2)  # [N, SIDES, 2]
    cross = torch.einsum("jc,njp->ncp", canonical, local)  # sum_j c_j p_j^T
    gram = torch.einsum("njp,njq->npq", local, local)  # sum_j p_j p_j^T
    det = gram[:, 0, 0] * gram[:, 1, 1] - gram[:, 0, 1] * gram[:, 1, 0]
    singular = (det.abs() <= 1e-12) | invalid
    gram_inverse = torch.empty_like(gram)
    safe_det = torch.where(singular, torch.ones_like(det), det)
    gram_inverse[:, 0, 0] = gram[:, 1, 1] / safe_det
    gram_inverse[:, 0, 1] = -gram[:, 0, 1] / safe_det
    gram_inverse[:, 1, 0] = -gram[:, 1, 0] / safe_det
    gram_inverse[:, 1, 1] = gram[:, 0, 0] / safe_det
    texture = cross @ gram_inverse  # [N, 2, 2]
    eye2 = torch.eye(2, dtype=vertices.dtype, device=vertices.device)
    texture = torch.where(singular.view(-1, 1, 1), eye2.expand_as(texture), texture)

    # View-direction restoration: R_orig R_new^T maps the edited primitive's frame
    # back to the frame the view branch was trained in.
    if reference_q is not None:
        restore = quaternion_to_matrix(reference_q.to(vertices.dtype)) @ rotation.transpose(1, 2)
        restore = torch.where(invalid.view(-1, 1, 1), torch.eye(3, dtype=vertices.dtype, device=vertices.device).expand_as(restore), restore)
    else:
        restore = torch.eye(3, dtype=vertices.dtype, device=vertices.device).expand(vertices.shape[0], 3, 3)
    frames = identity_appearance_frames(vertices.shape[0], vertices.dtype, vertices.device)
    frames[:, 0:4] = texture.reshape(-1, 4)
    frames[:, 4:7] = restore[:, 0]
    frames[:, 8:11] = restore[:, 1]
    frames[:, 12:15] = restore[:, 2]
    if not piecewise:
        return m, log_scales, quaternion, frames.contiguous()

    # Enlarge the proxy octagon where a deformed corner lies outside it: its edge
    # normals are at (k + 1/2) * 2 pi / SIDES and its apothem is cos(pi / SIDES).
    edge = (torch.arange(SIDES, dtype=vertices.dtype, device=vertices.device) + 0.5) * (2.0 * torch.pi / SIDES)
    normals = torch.stack((torch.cos(edge), torch.sin(edge)), 1)
    octagon_norm = (local @ normals.T).amax(2) / torch.cos(torch.tensor(torch.pi / SIDES, dtype=vertices.dtype))
    grow = octagon_norm.amax(1).clamp_min(1.0)
    grow = torch.where(invalid, torch.ones_like(grow), grow)
    log_scales = (log_scales + torch.log(grow).unsqueeze(1)).contiguous()
    corners = local / grow.view(-1, 1, 1)
    corners = torch.where(invalid.view(-1, 1, 1), canonical.expand_as(corners), corners)
    nxt = torch.roll(corners, -1, dims=1)
    a, c = corners[..., 0], corners[..., 1]  # P_j = [[a, b], [c, d]], columns p_j, p_{j+1}
    b, d = nxt[..., 0], nxt[..., 1]
    det = a * d - b * c
    safe = torch.where(det.abs() > 1e-12, det, torch.ones_like(det))
    wedges = torch.stack((d / safe, -b / safe, -c / safe, a / safe), 2)  # rows: alpha, beta
    wedges = torch.where((det.abs() > 1e-12).unsqueeze(2), wedges, torch.zeros_like(wedges))
    return m, log_scales, quaternion, frames.contiguous(), wedges.reshape(-1, 4 * SIDES).contiguous()


def torn_primitives(vertices: torch.Tensor, q: torch.Tensor, min_wedge_ratio: float = 0.0) -> torch.Tensor:
    """Primitives whose edited proxy polygon is no longer star-shaped around its centroid.

    The polygon is split into the SIDES wedges (centroid, corner j, corner j + 1); their
    signed areas are measured about the normal of the refitted frame ``q`` (from
    vertices_to_primitives, whose tangent axes follow corners 0 and SIDES / 4, so an
    intact polygon, mirrored or not, has all areas positive). A primitive is torn when
    its smallest wedge area is <= ``min_wedge_ratio`` times the mean wedge area: the edit
    folded the polygon over itself or collapsed part of it (e.g. a cage hinge passing
    through the primitive), which no single planar primitive can represent. Returns a
    bool mask [N].
    """
    centered = vertices - vertices.mean(1, keepdim=True)
    normal = quaternion_to_matrix(q.to(vertices.dtype))[:, :, 2]
    area = (torch.cross(centered, torch.roll(centered, -1, dims=1), dim=2) * normal.unsqueeze(1)).sum(2)
    mean_area = area.mean(1)
    return ~((mean_area > 0) & (area.amin(1) > min_wedge_ratio * mean_area))


def training_min_elevation(scene_path: Path) -> float:
    """Lowest camera elevation (degrees above the z = 0 plane, seen from the origin) of transforms_train.json."""
    frames = json.loads((Path(scene_path) / "transforms_train.json").read_text())["frames"]
    position = torch.tensor([[row[3] for row in f["transform_matrix"][:3]] for f in frames], dtype=torch.float64)
    return float(torch.rad2deg(torch.asin(position[:, 2] / position.norm(dim=1))).min())


def lift_view_restoration(
    frames: torch.Tensor, centers: torch.Tensor, camera_origin: torch.Tensor, min_elevation_deg: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the restored view direction inside the elevation range of the training cameras.

    R (frames[:, 4:15], see vertices_to_primitives) maps the view direction of the edited
    primitive into its original frame. Where an edit turns a primitive over, the restored
    direction corresponds to a camera below the lowest training camera (z up), a direction
    the decoder never saw (NeRF Synthetic: upper hemisphere only), and its output is an
    extrapolation (e.g. blown-out highlights). For one camera, the direction from
    ``camera_origin`` to each primitive centre is restored; where its camera elevation is
    below ``min_elevation_deg``, R is followed by the smallest rotation lifting it to that
    elevation (same azimuth). Returns (frames, lifted mask [N]).
    """
    restore = torch.stack((frames[:, 4:7], frames[:, 8:11], frames[:, 12:15]), 1)
    view = torch.nn.functional.normalize(centers - camera_origin.to(centers).view(1, 3), dim=1)
    restored = (restore @ view.unsqueeze(2)).squeeze(2)
    sin_e, cos_e = math.sin(math.radians(min_elevation_deg)), math.cos(math.radians(min_elevation_deg))
    lifted = -restored[:, 2] < sin_e  # view direction points down from a camera above the object
    if not bool(lifted.any()):
        return frames, lifted
    source = restored[lifted]
    horizontal = torch.nn.functional.normalize(source[:, :2], dim=1)
    target = torch.cat((horizontal * cos_e, torch.full_like(source[:, :1], -sin_e)), 1)
    axis = torch.cross(source, target, dim=1)
    sin_a, cos_a = axis.norm(dim=1).view(-1, 1, 1), (source * target).sum(1).view(-1, 1, 1)
    k = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cross = torch.zeros((k.shape[0], 3, 3), dtype=k.dtype, device=k.device)
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    cross = cross - cross.transpose(1, 2)
    lift = torch.eye(3, dtype=k.dtype, device=k.device) + sin_a * cross + (1.0 - cos_a) * (cross @ cross)  # Rodrigues
    restore = restore.clone()
    restore[lifted] = lift @ restore[lifted]
    frames = frames.clone()
    frames[:, 4:7], frames[:, 8:11], frames[:, 12:15] = restore[:, 0], restore[:, 1], restore[:, 2]
    return frames.contiguous(), lifted


def deform_vertices(
    vertices: torch.Tensor,
    deformation: str | None,
    amplitude: float = 0.1,
    frequency: float = 8.0,
    rotation_z_degrees: float = 0.0,
    phase_shift_degrees: float = 0.0,
) -> torch.Tensor:
    """Rotate around world Z, then apply an optional point-wise deformation.

    sin / sin2: sine displacement along Z (amplitude, frequency, phase).
    twist: rotation about Z whose angle grows with Z (amplitude = degrees per unit of Z, frequency unused).
    stretch: anisotropic scaling of X by (1 + amplitude) around the origin (a pure shear for primitives
             whose tangent axes are oblique to X; the case the texture correction A is made for).
    bend: X-dependent rotation about Y (amplitude = degrees per unit of X).
    """
    if deformation is None:
        return vertices
    if deformation in ("twist", "stretch", "bend"):
        angle = torch.as_tensor(rotation_z_degrees * (torch.pi / 180.0), dtype=vertices.dtype, device=vertices.device)
        cosine, sine = torch.cos(angle), torch.sin(angle)
        x = cosine * vertices[:, :, 0] - sine * vertices[:, :, 1]
        y = sine * vertices[:, :, 0] + cosine * vertices[:, :, 1]
        z = vertices[:, :, 2]
        phase = torch.as_tensor(phase_shift_degrees * (torch.pi / 180.0), dtype=vertices.dtype, device=vertices.device)
        if deformation == "stretch":
            x = x * (1.0 + amplitude * (0.5 + 0.5 * torch.cos(phase)))
        elif deformation == "twist":
            theta = torch.as_tensor(amplitude * (torch.pi / 180.0), dtype=vertices.dtype, device=vertices.device) * z * (0.5 + 0.5 * torch.cos(phase))
            x, y = torch.cos(theta) * x - torch.sin(theta) * y, torch.sin(theta) * x + torch.cos(theta) * y
        else:  # bend
            theta = torch.as_tensor(amplitude * (torch.pi / 180.0), dtype=vertices.dtype, device=vertices.device) * x * (0.5 + 0.5 * torch.cos(phase))
            x, z = torch.cos(theta) * x + torch.sin(theta) * z, -torch.sin(theta) * x + torch.cos(theta) * z
        return torch.stack((x, y, z), 2)
    if deformation in ("sin", "sin2"):
        angle = torch.as_tensor(
            rotation_z_degrees * (torch.pi / 180.0),
            dtype=vertices.dtype,
            device=vertices.device,
        )
        cosine, sine = torch.cos(angle), torch.sin(angle)
        phase = torch.as_tensor(
            phase_shift_degrees * (torch.pi / 180.0),
            dtype=vertices.dtype,
            device=vertices.device,
        )
        result = torch.empty_like(vertices)
        result[:, :, 0] = cosine * vertices[:, :, 0] - sine * vertices[:, :, 1]
        result[:, :, 1] = sine * vertices[:, :, 0] + cosine * vertices[:, :, 1]
        result[:, :, 2] = vertices[:, :, 2]
        result[:, :, 2] += amplitude * torch.sin(
            frequency * result[:, :, 0] + phase
        )
        if deformation == "sin2":
            result[:, :, 2] += amplitude * torch.sin(
                frequency * result[:, :, 1] + phase
            )
        return result
    raise ValueError(f"Unknown deformation: {deformation}")


def write_edit_ply(path: Path, vertices: torch.Tensor) -> None:
    """Write polygons plus IDs; IDs allow importers to reorder vertices safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = vertices.detach().cpu().numpy().astype(np.float32, copy=False)
    count = xyz.shape[0]
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("primitive_id", "i4"), ("corner_id", "i4")]
    records = np.empty(count * SIDES, dtype=dtype)
    records["x"], records["y"], records["z"] = xyz.reshape(-1, 3).T
    records["primitive_id"] = np.repeat(np.arange(count, dtype=np.int32), SIDES)
    records["corner_id"] = np.tile(np.arange(SIDES, dtype=np.int32), count)
    faces = np.empty(count, dtype=[("vertex_indices", "i4", (SIDES,))])
    faces["vertex_indices"] = np.arange(count * SIDES, dtype=np.int32).reshape(count, SIDES)
    PlyData((PlyElement.describe(records, "vertex"), PlyElement.describe(faces, "face")), text=False).write(str(path))


def read_edit_ply(path: Path, expected_primitives: int) -> torch.Tensor:
    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    xyz = np.stack((vertex["x"], vertex["y"], vertex["z"]), 1).astype(np.float32)
    expected_vertices = expected_primitives * SIDES
    if len(xyz) != expected_vertices:
        raise ValueError(f"{path}: expected {expected_vertices} vertices, found {len(xyz)}")
    names = {prop.name for prop in vertex.properties}
    if {"primitive_id", "corner_id"} <= names:
        primitive_raw = np.asarray(vertex["primitive_id"])
        corner_raw = np.asarray(vertex["corner_id"])
        if not np.all(primitive_raw == primitive_raw.astype(np.int64)) or not np.all(
            corner_raw == corner_raw.astype(np.int64)
        ):
            raise ValueError(f"{path}: primitive_id/corner_id contains non-integers")
        primitive = primitive_raw.astype(np.int64)
        corner = corner_raw.astype(np.int64)
        if np.any(primitive < 0) or np.any(primitive >= expected_primitives) or np.any(corner < 0) or np.any(corner >= SIDES):
            raise ValueError(f"{path}: primitive_id/corner_id is out of range")
        key = primitive * SIDES + corner
        if len(np.unique(key)) != expected_vertices:
            raise ValueError(f"{path}: duplicate or missing primitive_id/corner_id pairs")
        ordered = np.empty_like(xyz)
        ordered[key] = xyz
        xyz = ordered
    elif "face" in {element.name for element in ply.elements}:
        faces = ply["face"].data["vertex_indices"]
        if len(faces) == expected_primitives and all(
            len(face) == SIDES for face in faces
        ):
            indices = np.stack(faces).astype(np.int64, copy=False)
            if np.any(indices < 0) or np.any(indices >= expected_vertices):
                raise ValueError(f"{path}: face contains an invalid vertex index")
            xyz = xyz[indices].reshape(expected_vertices, 3)
    return torch.from_numpy(xyz.reshape(expected_primitives, SIDES, 3))
