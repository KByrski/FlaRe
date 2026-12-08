"""Export the camera-visible geometry of a NeRF Synthetic .blend file to PLY.

Run inside Blender:
    blender -b scene.blend --python export_gt_blender.py -- out.ply out.json

The NeRF Synthetic cameras (transforms_*.json) are Blender world matrices, so
the evaluated, world-space triangles exported here align with them directly.
Included: every evaluated geometry instance (modifiers applied, particle and
collection instances realized) at the file's current frame that renders to
the camera. Excluded: objects hidden for rendering, in excluded/holdout
collections, invisible to camera rays, shadow catchers and holdouts, and
particle emitters whose instancer is not rendered.
"""

import json
import struct
import sys

import bpy
import numpy as np


def layer_collection_states(view_layer):
    states = {}

    def walk(layer_collection, hidden):
        hidden = (
            hidden
            or layer_collection.exclude
            or layer_collection.holdout
            or layer_collection.collection.hide_render
        )
        states[layer_collection.collection.name] = hidden
        for child in layer_collection.children:
            walk(child, hidden)

    walk(view_layer.layer_collection, False)
    return states


def object_renders(obj, collection_hidden):
    if obj.hide_render:
        return False
    if not getattr(obj, "visible_camera", True):
        return False
    if getattr(obj, "is_shadow_catcher", False) or getattr(obj, "is_holdout", False):
        return False
    collections = obj.users_collection
    if collections and all(collection_hidden.get(c.name, False) for c in collections):
        return False
    return True


def apply_render_settings(scene):
    """Background Blender evaluates the depsgraph with VIEWPORT settings.
    Switch every viewport-only control to its render value so the exported
    geometry is what Cycles rendered (e.g. chair subsurf 0 -> 2, lego bricks
    with subsurf disabled only in the viewport, mic subsurf 1 -> 2)."""
    simplify = scene.render.use_simplify
    changes = 0
    for obj in bpy.data.objects:
        if obj.hide_viewport != obj.hide_render:
            obj.hide_viewport = obj.hide_render
            changes += 1
        for modifier in obj.modifiers:
            if modifier.show_viewport != modifier.show_render:
                modifier.show_viewport = modifier.show_render
                changes += 1
            if hasattr(modifier, "render_levels") and hasattr(modifier, "levels"):
                level = modifier.render_levels
                if simplify and modifier.type == "SUBSURF":
                    level = min(level, scene.render.simplify_subdivision_render)
                if modifier.levels != level:
                    modifier.levels = level
                    changes += 1
        data = obj.data
        if obj.type in {"CURVE", "FONT", "SURFACE"} and getattr(data, "render_resolution_u", 0) > 0:
            data.resolution_u = data.render_resolution_u
            if hasattr(data, "render_resolution_v") and data.render_resolution_v > 0:
                data.resolution_v = data.render_resolution_v
            changes += 1
        if obj.type == "META" and data.render_resolution > 0:
            data.resolution = data.render_resolution
            changes += 1
    for settings in bpy.data.particles:
        if settings.display_percentage != 100:
            settings.display_percentage = 100
            changes += 1
        if settings.child_type != "NONE" and settings.child_nbr != settings.rendered_child_count:
            settings.child_nbr = settings.rendered_child_count
            changes += 1
    for collection in bpy.data.collections:
        if collection.hide_viewport != collection.hide_render:
            collection.hide_viewport = collection.hide_render
            changes += 1
    bpy.context.view_layer.update()
    return changes


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    output_ply, output_json = argv[0], argv[1]

    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    render_changes = apply_render_settings(scene)
    print(f"RENDER_SETTINGS applied {render_changes} viewport->render changes "
          f"(simplify={scene.render.use_simplify})")
    collection_hidden = layer_collection_states(view_layer)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    vertices = []
    faces = []
    offset = 0
    report = []
    for instance in depsgraph.object_instances:
        evaluated = instance.object
        if evaluated.type not in {"MESH", "CURVE", "SURFACE", "META", "FONT"}:
            continue
        original = evaluated.original
        if instance.is_instance:
            parent = instance.parent.original if instance.parent else None
            if parent is None or not object_renders(parent, collection_hidden):
                continue
            # The instanced source may itself be hidden for rendering; its
            # instances still render. Camera visibility of the source holds.
            if not getattr(original, "visible_camera", True):
                continue
        else:
            if not object_renders(original, collection_hidden):
                continue
            # Particle emitters may hide their own mesh in renders.
            if original.particle_systems and not original.show_instancer_for_render:
                continue
        mesh = evaluated.to_mesh()
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        count_v = len(mesh.vertices)
        count_t = len(mesh.loop_triangles)
        if count_v == 0 or count_t == 0:
            evaluated.to_mesh_clear()
            continue
        local = np.empty(count_v * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", local)
        local = local.reshape(-1, 3)
        tris = np.empty(count_t * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        matrix = np.array(instance.matrix_world, dtype=np.float64)
        world = local @ matrix[:3, :3].T + matrix[:3, 3]
        vertices.append(world)
        faces.append(tris + offset)
        offset += count_v
        report.append({
            "object": original.name,
            "instance": bool(instance.is_instance),
            "parent": instance.parent.original.name if instance.parent else None,
            "vertices": count_v,
            "triangles": count_t,
            "bbox_min": world.min(0).tolist(),
            "bbox_max": world.max(0).tolist(),
        })
        evaluated.to_mesh_clear()

    vertices = np.concatenate(vertices).astype(np.float32)
    faces = np.concatenate(faces).astype(np.int32)
    with open(output_ply, "wb") as handle:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(vertices)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\n"
            "property list uchar int vertex_indices\nend_header\n"
        )
        handle.write(header.encode("ascii"))
        handle.write(vertices.tobytes())
        face_records = np.empty(
            len(faces), dtype=[("n", "u1"), ("v", "<i4", (3,))]
        )
        face_records["n"] = 3
        face_records["v"] = faces
        handle.write(face_records.tobytes())

    summary = {
        "blend_file": bpy.data.filepath,
        "frame": scene.frame_current,
        "render_setting_changes": render_changes,
        "vertices": int(len(vertices)),
        "triangles": int(len(faces)),
        "bbox_min": vertices.min(0).tolist(),
        "bbox_max": vertices.max(0).tolist(),
        "objects": report,
    }
    with open(output_json, "w") as handle:
        json.dump(summary, handle, indent=1)
    print(f"EXPORTED {len(vertices)} vertices, {len(faces)} triangles, "
          f"{len(report)} instances, bbox {summary['bbox_min']} {summary['bbox_max']}")


main()
