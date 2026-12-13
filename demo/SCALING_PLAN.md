# Multi-Room 3D Scaling & Performance Plan (`demo/SCALING_PLAN.md`)

**Target Hardware Baseline:** `13th Gen Intel Core i5-1335U` / Intel Iris Xe Integrated Graphics (`D3D11 ANGLE`), `1920x1080` viewport.  
**Step 3a Single-Room Baseline (`Balanced` preset):** `58.0–58.5 fps` (`avg 17.1–17.2 ms`, `p95 17.1–17.3 ms`, `109–113` draw calls, `~10.9k` tris, `0.57 s` load).

---

## 1. Bottlenecks Observed in Step 3a
- Unmerged static meshes produced `~112` draw calls for a single room (walls, baseboards, frames, furniture parts submitted individually, twice when casting directional shadows).
- Dynamic `PointLight` shadow cube-mapping originally added `+150` draw calls/frame and cut Iris Xe frame rates from `~58 fps` to `~43 fps`.
- `High` preset full-screen post-processing (`SMAAPass` + `UnrealBloomPass` + `1536` shadows) dropped to `~19–20 fps`, confirming multi-pass 1080p shaders exceed integrated GPU memory bandwidth.

## 2. Scaling Architecture for Multi-Room Expansion (Step 3b Onward)

### A. Static Mesh Merging by Material (Per Room)
- Inside each room (`Room_Bedroom1`, `Room_LivingRoom`, and later rooms), Blender joins all **static non-animated** geometry sharing the same material (`Mat_PlasterWall`, `Mat_OakFloor`, `Mat_BaseboardWhite`, `Mat_WarmWood`, etc.) after `LightMap` (`UV1`) smart-projection packing.
- Expected draw-call reduction: from `~35–45` static draw calls per room down to **`<= 10` static draw calls per room**.

### B. Room-Based Visibility Culling & Per-Room GLB Packaging
- Export each room cleanly as a modular asset (`bedroom_1.glb`, `living_room.glb`, etc.) alongside room lightmaps (`lm_<room>_day.png`, `lm_<room>_night.png`) and shared exterior backdrop / sky (`shared_exterior.glb`), enabling:
  1. Per-room GLB byte budgeting cleanly tracked toward the `<= 80 MB` whole-house cap.
  2. Frustum + adjacency visibility culling at runtime: only **active room + doorway-connected adjacent room(s)** stay `visible = true` (`distance`/room graph culling). Hidden rooms submit `0` draw calls and `0` shadow-pass triangles.

### C. GPU Instancing (`THREE.InstancedMesh`) for Repeated Furniture & Hardware
- Repeated architectural/furniture elements across rooms (dining/accent chairs, recessed ceiling downlights, door handles, interior door assemblies, curtain brackets) use shared `BufferGeometry` + `THREE.InstancedMesh` instead of duplicated scene nodes.

### D. Single Active Room Real-Time Lamp Light + Shadow Budget
- Keep **only the current room's lamp `PointLight`** active (`castShadow = false`; soft local illumination relies on each room's baked Day/Night Cycles lightmaps for bounce & contact shadows).
- Restrict real-time directional `sunLight` shadows (`1024x1024` on `Balanced`) to dynamic/foreground elements (`avatar`, spinning `fan` rotors, visible interior walls/furniture within active camera frustum).

### E. Texture Compression & Resolution Budget
- Attempt KTX2/Basis (`toktx`) texture compression; if unavailable natively without administrative system installs, downscale shared 1K PBR sets to `512x512` (JPEG/WebP in GLB) and share textures cleanly or keep `<= 512px` per room so projected 6-room GLB + lightmap footprint remains far below the `80 MB` ceiling (`< 25 MB` target).

### F. Preset & Performance Guardrails
- Keep **`Balanced`** as the default preset across all demos.
- Label **`High`** explicitly as **`High (needs stronger GPU)`** in UI/docs.
- **Stop & Re-Plan Threshold:** If `Balanced` drops below **`~45 fps`** at `1080p` after adding the second room (Living Room), halt building remaining rooms and optimize draw calls / shadow resolution / texture budgets first.
