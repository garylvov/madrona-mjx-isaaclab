# Madrona Batch Renderer Integration for Isaac Lab

**Status: Work in Progress**

This module provides a drop-in replacement for Isaac Lab's `TiledCamera` that uses Madrona's GPU rasterization for 10-100x faster rendering.

## Architecture

```
Isaac Sim (PhysX on GPU)
    |
    v
SceneToMadronaAdapter (extracts USD meshes, syncs transforms)
    |
    v
MadronaTiledCamera (drop-in TiledCamera replacement)
    |
    v
Madrona BatchRenderer (GPU rasterization at 10k-100k FPS)
    |
    v
RGB/Depth tensors --> Policy training
```

## Components

- `geometry.py` - USD mesh extraction and conversion to Madrona format
- `adapter.py` - Scene adapter that syncs Isaac Lab state to Madrona
- `camera.py` - MadronaTiledCamera class (TiledCamera drop-in)
- `camera_cfg.py` - Configuration for MadronaTiledCamera

## Supported Features

- [x] Mesh geometry extraction from USD
- [x] Procedural geometry (Cube, Sphere)
- [x] Articulation body transforms
- [x] Rigid object transforms
- [x] VisualizationMarkers (PointInstancers)
- [x] Light extraction (Distant, Sphere, Dome)
- [x] Madrona BatchRenderer integration (rasterizer/raytracer)
- [x] Texture extraction from USD materials (UsdPreviewSurface shaders)
- [x] UV coordinate extraction
- [x] JAX memory management for CUDA graph allocation

## Requirements

The adapter is this repo's `madrona_mjx_isaaclab` package. To build it from source inside
an Isaac Lab env (python 3.11, CUDA 12.8, jax<0.6) see "Build from source inside an existing
env" in the top-level README. gigastrap carries this repo as the submodule
`third_party/madrona-mjx-isaaclab` and builds it with
`pixi run -e gsi doit utils:build-madrona-mjx`.

## Usage

```python
from madrona_mjx_isaaclab.camera_cfg import MadronaTiledCameraCfg

# In your env config, replace TiledCameraCfg with MadronaTiledCameraCfg
camera = MadronaTiledCameraCfg(
    prim_path="/World/envs/env_.*/camera",
    width=128,
    height=128,
    data_types=["rgb", "depth"],
)
```

## Testing

gigastrap's `scripts/isaaclab/madrona_geometry_extraction.py --headless` checks geometry
extraction on its orient-cube task (no Madrona required).

## Limitations

- Only RGB and depth output (no segmentation, normals, etc.)
- No deformable/cloth/fluid rendering
- Simplified materials (no PBR, no transparency)
- No ray-traced effects (realistic shadows, reflections)

## Expected Performance

| Config | RTX TiledCamera | MadronaTiledCamera | Speedup |
|--------|-----------------|---------------------|---------|
| 128x128, 4096 envs | ~100 FPS | ~15,000 FPS | 150x |

## Troubleshooting

### CUDA_ERROR_OUT_OF_MEMORY during initialization

**Symptom:**
```
Error at .../madrona/src/mw/cuda_exec.cpp:2287 in CUgraphExec madrona::makeTaskGraphRunGraph(...)
CUDA_ERROR_OUT_OF_MEMORY: out of memory
```

**Cause:** JAX takes all GPU memory by default before Madrona can allocate CUDA graphs.

**Solution:** Limit JAX memory fraction before any JAX imports:
```python
import os
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.1'  # Use 10% for JAX
```

This is already set in `camera.py`, but if running standalone scripts, add this before importing JAX/madrona_mjx.

### Freeze after "Using rasterizer" or "Using raytracer"

**Symptom:** Script hangs indefinitely after printing renderer type.

**Causes:**
1. GPU memory exhausted (see OOM fix above)
2. LD_LIBRARY_PATH not set for Vulkan loader

**Solution:** Ensure LD_LIBRARY_PATH includes Isaac Sim's Vulkan deps:
```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps:$LD_LIBRARY_PATH
```

Or use the pixi tasks which set this automatically:
```bash
pixi run -e gsi rslg-madrona-debug
```

### Textures not appearing on cubes

**Symptom:** Cube renders with solid color instead of texture.

**Causes:**
1. Texture file not found (check path resolution logs)
2. Using MuJoCo primitive boxes instead of mesh geoms (primitives don't support textures)

**Solution for Isaac Lab:**
- Textures are automatically downloaded: `pixi run -e gsi download-isaac-assets`
- USD mesh geoms (like DexCube.usd) support textures; MuJoCo primitive boxes don't
- Check logs for `[MeshGeometryAdapter] Loaded texture:` to confirm loading

### "ModuleNotFoundError: No module named 'madrona_mjx._madrona_mjx_batch_renderer'"

**Cause:** madrona_mjx not built or installed.

**Solution:**
```bash
# In gigastrap: builds the C++ extensions and installs the package into gsi
pixi run -e gsi doit utils:build-madrona-mjx
```

### "Scan across Model with zero DoFs unsupported" (MJX only)

**Cause:** MuJoCo MJX requires at least one degree of freedom in the model.

**Solution:** Add a freejoint to a body:
```xml
<body name="object">
  <freejoint/>
  <geom type="box" .../>
</body>
```

### Illegal memory access during render

**Symptom:**
```
Error at .../cuda_exec.cpp:2759 in void madrona::MWCudaExecutor::run(...)
an illegal memory access was encountered
```

**Cause:** Scene may be missing required elements (ground plane, proper geometry).

**Solution:** Ensure scene has:
- At least one ground plane (geom_type 0)
- Valid camera with proper transform
- Bodies with proper DOFs for MJX

## Comparing against PhysX RTX

In gigastrap, `pixi run -e gsi doit camera:madrona-vs-physx-frames` builds the
dual-camera Allegro cube scene with both PhysX RTX cameras and the Madrona multi-camera
sensor, then writes PNGs per step, env and view (PhysX, Madrona, and both side by side)
for the rasterizer and then the raytracer, under `$FLEET_RESULTS_DIR` (or `logs/`)
`/madrona-vs-physx-frames/`. Its log also prints each cube and hand mesh's bound material
and shader inputs (`[material-report]`), seen through instance proxies and through the
prototypes the adapter walks. Extra flags reach both runs (`--size 48`, `--save_steps 5 40`).

## Quick Test Commands (gigastrap pixi tasks)

```bash
# Test Madrona builds correctly (no Isaac Lab)
pixi run -e gsi madrona-debug

# Test with Isaac Lab (few envs for debugging)
pixi run -e gsi rslg-madrona-debug -- --num_envs 4

# Download required textures from Isaac Nucleus
pixi run -e gsi download-isaac-assets
```

## Debug Notes (Key Learnings)

These are the critical fixes discovered during integration debugging:

### Quaternion Format (wxyz, not xyzw)
MuJoCo and Madrona use **wxyz** format (w at index 0). Do NOT convert to xyzw.

### Texture Size Cap
Every texture is downsampled to a maximum edge before upload. The cap is the camera cfg's
`max_texture_size` (shared by all views of one renderer), else the `MADRONA_MAX_TEXTURE_SIZE`
env var, else 512. 0 disables downsampling.

### Texture Slot 1 for Diffuse
MuJoCo uses **slot 1** for diffuse textures:
```python
mat_tex_ids[material_id, 1] = texture_id  # NOT slot 0!
```

### Texture Data Format
Convert RGBA to RGB, then insert 255 alpha every 3 bytes:
```python
tex_rgb = pixels[:, :, :3].flatten()
tex_data = np.insert(tex_rgb, np.arange(3, len(tex_rgb), 3), 255)
tex_nchans = [3]  # Report as 3 channels despite RGBA data
```

### UV Interpolation (Face-Varying)
USD uses face-varying UV interpolation. Duplicate vertices to match UV count when `interpolation == "faceVarying"`.

### Instanceable USD Support
Instanceable prims don't have children in normal scene graph. Check `prim.IsInstance()` and traverse `stage.GetPrototypes()`.

### MuJoCo/Madrona Geometry Types
- 0=plane, 2=sphere, 3=capsule, 5=cylinder, 6=box, 7=mesh
- `geom_data_ids`: mesh index for type 7, -1 for primitives

### Working Camera Setup
```python
cam_pos = [0.8, -0.8, 0.6]
cam_quat = [0.8804763, -0.27984816, -0.11591689, 0.3647052]  # wxyz
```

## References

- Madrona Engine (https://madrona-engine.github.io/)
- Madrona MJX (https://github.com/shacklettbp/madrona_mjx)
- SIGGRAPH Asia 2024 Paper (https://madrona-engine.github.io/renderer.html)
