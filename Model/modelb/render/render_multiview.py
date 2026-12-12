#!/usr/bin/env python3
"""
render_multiview.py — run INSIDE Blender to render a GLB into N views + camera poses.

  blender --background --python render_multiview.py -- <glb> <outdir> <nviews> <res>

Produces <outdir>/view_XX.png + meta.json (center, size, per-view 4x4 camera world matrix).
This is the real multi-view material for the hybrid Z: images ground slots; the poses +
consistent geometry are what a field/3DGS later fits. Robust to arbitrary GLB transforms —
we frame cameras on a ring around the object's world bbox center (no mesh re-parenting).
"""
import bpy, sys, os, math, json
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
glb, outdir, nviews, res = argv[0], argv[1], int(argv[2]), int(argv[3])
os.makedirs(outdir, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.ops.import_scene.gltf(filepath=glb)
except Exception as e:
    print("IMPORT_FAIL", repr(e)); sys.exit(2)

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    print("NO_MESH"); sys.exit(3)

# world-space bounding box over all mesh corners
mn = Vector((1e18, 1e18, 1e18)); mx = -mn
for o in meshes:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        for i in range(3):
            mn[i] = min(mn[i], w[i]); mx[i] = max(mx[i], w[i])
center = (mn + mx) / 2
size = max((mx - mn).x, (mx - mn).y, (mx - mn).z) or 1.0
radius = size * 2.2

# even ambient lighting via world background (no lamp rig needed)
world = bpy.data.worlds.new("W"); bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[1].default_value = 1.4

# camera that always looks at the object's center
cam_data = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cam_data)
bpy.context.scene.collection.objects.link(cam); bpy.context.scene.camera = cam
tgt = bpy.data.objects.new("tgt", None); tgt.location = center
bpy.context.scene.collection.objects.link(tgt)
con = cam.constraints.new("TRACK_TO"); con.target = tgt
con.track_axis = "TRACK_NEGATIVE_Z"; con.up_axis = "UP_Y"

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 16
scene.render.resolution_x = res; scene.render.resolution_y = res
scene.render.image_settings.file_format = "PNG"
# CPU render: Cycles CPU kernels are PRECOMPILED (no slow runtime OptiX/CUDA kernel
# compilation), and this pod has 208 cores — so at 16 samples/128px it starts instantly
# and finishes in ~1s/frame. GPU would stall minutes on first-time kernel compilation.
scene.cycles.device = "CPU"

poses = []
el = math.radians(20)
for i in range(nviews):
    az = 2 * math.pi * i / nviews
    cam.location = (
        center.x + radius * math.cos(el) * math.cos(az),
        center.y + radius * math.cos(el) * math.sin(az),
        center.z + radius * math.sin(el),
    )
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(outdir, f"view_{i:02d}.png")
    bpy.ops.render.render(write_still=True)
    poses.append({"view": i, "az": az,
                  "cam_world": [list(r) for r in cam.matrix_world]})

json.dump({"center": list(center), "size": size, "radius": radius,
           "res": res, "nviews": nviews, "poses": poses},
          open(os.path.join(outdir, "meta.json"), "w"))
print("RENDER_OK", outdir, nviews)
