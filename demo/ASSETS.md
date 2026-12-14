# Verified Asset & Software License Ledger (`demo/`)

All external assets in `demo/` were audited against their live download pages before inclusion, use **CC0 1.0** or permissive open-source licenses allowing free redistribution, contain no brand logos or copyrighted models, and remain excluded from Git binaries per [DEMO_RULES.md](DEMO_RULES.md).

## 1. Rigged Avatar & Animations
- **Asset:** Animated Characters Protagonists (`v1.2` — `character-medium.glb`, `idle.glb`, `walk.glb`, `skater-masculine.png`)
- **Author:** Kenney
- **Source & Verified Download Page:** <https://kenney.nl/assets/animated-characters-1>
- **License:** **CC0 1.0 Universal (Creative Commons Zero / Public Domain)** — verified on `https://kenney.nl/assets/animated-characters-1` and `License.txt` inside the archive (`http://creativecommons.org/publicdomain/zero/1.0/`). Redistribution and modification permitted without attribution required.

## 2. HDRI Environment & PBR Surface Textures (Capped at 1K <= 2K)
- **HDRI Environment:** `small_empty_room_3` (`1k .hdr`)
  - **Author:** Sergej Majboroda (hosted on Poly Haven)
  - **Source & Verified Page:** <https://polyhaven.com/a/small_empty_room_3>
  - **License:** **CC0 1.0 Universal** (verified on <https://polyhaven.com/license>).
- **Oak Laminate Floor PBR Set:** `laminate_floor_02` (`1k` diffuse, `nor_gl`, `arm`)
  - **Authors:** Dario Barresi, Charlotte Baglioni (Poly Haven)
  - **Source & Verified Page:** <https://polyhaven.com/a/laminate_floor_02>
  - **License:** **CC0 1.0 Universal** (verified on <https://polyhaven.com/license>).
- **Architectural Wall Plaster PBR Set:** `plastered_wall_04` (`1k` diffuse, `nor_gl`, `arm`)
  - **Author:** Rob Tuytel (Poly Haven)
  - **Source & Verified Page:** <https://polyhaven.com/a/plastered_wall_04>
  - **License:** **CC0 1.0 Universal** (verified on <https://polyhaven.com/license>).
- **Furniture Wood PBR Set:** `fine_grained_wood` (`1k` col, `nor_gl`, `arm`)
  - **Author:** Poly Haven Contributors
  - **Source & Verified Page:** <https://polyhaven.com/a/fine_grained_wood>
  - **License:** **CC0 1.0 Universal** (verified on <https://polyhaven.com/license>).

## 3. Authored 3D Architectural, Procedural Tile & Wall Artwork Assets
- **3D House Geometry:** Single-storey 6-zone smart-home environment (`bedroom_1`, `living_room`, `kitchen`, `hallway`, `bathroom`, `bedroom_2`, plus `shared_exterior`), including doors, windows, pleated curtains, appliances, smart front door lock, furniture, and animations.
- **Procedural 1K Architectural Tiles & 512px Framed Artworks:** Project-authored `1024×1024` matte porcelain tile PBR textures (`Mat_KitchenTile`, `Mat_BathTile`) and `512×512` minimalist geometric canvas prints (`Mat_ArtBedroom1`, `Mat_ArtLiving`, `Mat_ArtBedroom2`, `Mat_ArtHallway`) generated procedurally with `numpy` in `demo/blender/scene_utils.py`.
- **Author:** Project team (generated procedurally via headless Blender 5.1 Python scripts in `demo/blender/`).
- **License:** **MIT License** (matching repository [LICENSE](../LICENSE)). Zero third-party copyrighted artwork used.

## 4. Runtime Web, Compression & Python Software Packages (Pinned Locally)
- **Three.js** (`0.187.0`, including `GLTFLoader`, `DRACOLoader`, bundled local `draco/gltf/` WASM/JS decoder copied by `copy-draco.mjs`, `HDRLoader`, `EffectComposer`, `RenderPass`, `UnrealBloomPass`, `SMAAPass`, `OutputPass`) — **MIT License** (`Apache-2.0` for Google Draco decoder files inside `three/examples/jsm/libs/draco/gltf/`).
- **Vite** (`6.4.6`, build tooling pinned in [package-lock.json](frontend/package-lock.json)) — **MIT License**.
- **Backend / Verification Stack:** `numpy==2.5.5` (**BSD-3-Clause**), `fastapi==0.168.0` (**MIT**), `uvicorn==0.56.0` (**BSD-3-Clause**), `playwright==1.66.0` (**Apache-2.0**), `Pillow` (**HPND/MIT-like** used strictly by [make_watermarks.py](blender/make_watermarks.py)), pinned in [requirements-demo.txt](requirements-demo.txt).
- **3D Scene Authoring & Offline Rendering:** **Blender 5.1.0** (**GPL-2.0-or-later** tool binary invoked headlessly via `demo/blender/` Python scripts; scripts are MIT-licensed repository code).

## 5. Redistributable Pre-Built Asset Release Bundle (`bci-demo-assets-v1.zip`)
- Built locally by [package_assets.py](blender/package_assets.py) into `demo/releases/bci-demo-assets-v1.zip` (excluded from Git via `.gitignore`).
- Bundles only the **21 runtime files** required by the 6-zone interactive house (`avatar.glb`, `shared_exterior.glb`, `bedroom_1.glb`, `living_room.glb`, `kitchen.glb`, `hallway.glb`, `bathroom.glb`, `bedroom_2.glb`, `env/small_empty_room_3_1k.hdr`, and 12 `baked/lm_*.png` lightmaps; `22,287,728` bytes uncompressed -> `21,274,548` bytes compressed), alongside `ASSETS_LICENSE.txt` and `ASSETS_MANIFEST.json`.
- **License Compatibility:** Every third-party source asset (`Kenney` character + animations, `Poly Haven` HDRI + PBR textures) is **CC0 1.0 Universal**; all project-authored Blender meshes, baked lightmaps, procedural tiles, and geometric wall artworks are **MIT License**. Both allow free redistribution in a GitHub Release zip without restriction.
