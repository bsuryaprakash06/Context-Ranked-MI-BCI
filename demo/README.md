> **Simulated decoder and households. Not a real BCI. No patient data.**

# Context-Ranked Motor-Imagery Smart-Home Demo (simulated)

Interactive 3D smart-home demonstrator wrapping the existing research context engine (`src/bci_study/`) inside a local FastAPI backend and a locally bundled Three.js house authored in Blender 5.1. This demonstrator is strictly for presentations, mentor review, and portfolio inspection — **it is never a source of results for the paper**.

---

## 1. Non-Negotiable Scientific & Honesty Boundaries

- **Simulated BCI Only (Never Patient Data):** All decoded MI presses come from simulated confusion matrices (via the 25–95% accuracy slider or `src/bci_study/mi_display_eval.py`). Neither live EEG hardware nor patient recordings are used.
- **MI Supplies 4 Discrete Commands Only:** Free-form thoughts cannot be decoded from EEG. Only four motor-imagery classes exist:
  - `left_fist` = Cursor Up (`1`)
  - `right_fist` = Cursor Down (`2`)
  - `both_feet` = Select (`3`)
  - `both_fists` = Cancel / Undo (`4`)
  *(Tongue imagery was not measured in PhysioNet EEGMMIDB and is excluded.)*
- **Avatar Walking Is Strictly an Operator Tool:** Moving with `WASD`, clicking the floor, or clicking the floor mini-map is an operator navigation aid standing in for room-level context. Walking is **never** thought-controlled.
- **No Writes to `results/`:** Demo endpoints (`/api/reset`, `/api/set_context`, `/api/press`, `/api/run_comparison`, `/api/export_csv`) run purely in memory and never modify `results/` or `src/bci_study/`. Fixed Menu uses the engine's alphabetical order (`AC/Fan Off` through `Temp Up`; `Sleep` is row 9 / item 10).
- **Free-Play Mode Is Not Paper Evidence:** **Free-play mode** lets operators change context sliders and update online cue weights interactively from operator choices; exploratory Free-play sessions are **not** paper evidence.
- **CSV & Comparison Labels:** Session CSV downloads include `seed`, `mode`, and header `# demo session, not paper results | Simulated decoder and households. Not a real BCI. No patient data.`. 5-strategy comparisons run the parity-tested batch evaluator and carry `"demo runs, not paper results"`.

---

## 2. Slider Discretization & Room Mapping (Demo Choices, Not Paper-Derived)

Continuous UI sliders in Free-play mode are mapped to symbolic engine cues by `demo/backend/discretizer.py`. These numeric cutoffs are **demo operator UI choices, not paper-derived**:

| Context Cue | Operator UI Input | Discrete Engine Values & Cutoffs |
| --- | --- | --- |
| `time_of_day` | Time slider (`0.0–24.0 h`) | `morning` (`5.0 <= h < 12.0`), `afternoon` (`12.0 <= h < 17.0`), `evening` (`17.0 <= h < 21.0`), `night` (`h >= 21.0 or h < 5.0`) |
| `temperature` | Temperature slider (`15–32 °C`) | `cool` (`< 20.0`), `comfortable` (`20.0 <= t <= 25.0`), `warm` (`> 25.0`) |
| `light` | Light slider (`0–100 %`) | `dark` (`< 25.0`), `dim` (`25.0 <= l <= 65.0`), `bright` (`> 65.0`) |
| `room` | 3D Avatar zone (`185.6 m²` house) | `Bedroom 1` & `Bedroom 2` -> `bedroom`; `Living Room` -> `living_room`; `Kitchen` -> `kitchen`; `Hallway` -> `entryway`; `Bathroom` -> decorative (`"No devices here"`, keeps previous effective room cue) |

Default ranking parameters are loaded directly from [step_e_frozen_config.json](../results/step_e_frozen_config.json) (`selected_learning_rate = 0.12`, `selected_alpha = 0.25`, `budget = 25`, `menu_size = 12`).

---

## 3. Single-Command Run & Fresh-Clone Build Recipe

Pre-generated GLB binaries, baked lightmaps, downloaded CC0 HDRIs/textures, `node_modules/`, `dist/`, release archives, and offline renders are excluded from Git (`.gitignore`). Launching before populating assets shows an on-screen **"3D Demo Assets Not Found"** recovery guide rather than a blank screen.

### Step A — Create Python Environment & Install Dependencies (Fresh Clone)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r demo\requirements-demo.txt
npm --prefix demo/frontend install
```
*(Note: `demo/requirements-demo.txt` pins `numpy==2.5.5`, `fastapi==0.168.0`, `uvicorn==0.56.0`, and `playwright==1.66.0`; only `numpy==2.5.5` is shared with the root `requirements-lock.txt`, so the interactive demo avoids needing the offline EEG/PyTorch stack. `demo/backend/config.py` resolves `src/` automatically.)*

### Step B — Obtain or Rebuild the 3D Assets (21 Files, `CC0 1.0` + `MIT`)

**Option 1 (Fastest, No Blender Required — Release Zip `bci-demo-assets-v1.zip`):**
Download `bci-demo-assets-v1.zip` (`21,274,548` bytes; SHA-256 `9c773ba62f61115c35dcd6735da542faa572a376cb918c5f64bcf8c3ee939e0c`) from the GitHub release page:
- **Release URL:** <https://github.com/bsuryaprakash06/Context-Ranked-MI-BCI/releases/tag/demo-assets-v1>
- **Release Download:** Once this repository is public, `bci-demo-assets-v1.zip` can be downloaded directly from the release URL above without signing in (while the repository is still private, collaborator sign-in via browser or `gh release download` is required):
```powershell
gh release download demo-assets-v1 --repo bsuryaprakash06/Context-Ranked-MI-BCI --pattern bci-demo-assets-v1.zip
Get-FileHash bci-demo-assets-v1.zip -Algorithm SHA256
Expand-Archive -Path "bci-demo-assets-v1.zip" -DestinationPath "demo\frontend\public" -Force
npm --prefix demo/frontend run build
```
*(Or package locally from already-built files via `.\.venv\Scripts\python.exe demo\blender\package_assets.py`.)*

**Option 2 (Rebuild From Scratch via Blender 5.1.0):**
```powershell
blender -b -P demo/blender/fetch_assets.py
blender -b -P demo/blender/build_house.py
blender -b -P demo/blender/build_avatar.py
npm --prefix demo/frontend run build
```

### Step C — Optional Watermarked Offline Renders (Cycles Stills + Eevee Walkthrough)
```powershell
.\.venv\Scripts\python.exe demo\blender\make_watermarks.py
blender -b -P demo/blender/offline_renders.py -- --mode step6-all --fps 30 --duration 20.0 --width 1920 --height 1080 --hq-samples 96 --time-budget 1200 --video-time-budget 1500
```

### Step D — Single Command to Start Everything Locally
```powershell
.\.venv\Scripts\python.exe demo\run_demo.py
```
Then open **`http://127.0.0.1:8000/`** (bound strictly to `127.0.0.1` with localhost-only CORS). Or start Uvicorn directly with `.\.venv\Scripts\python.exe -m demo.backend.app`.

---

## 4. Graphics Presets & Measured Hardware Disclosure (`i5-1335U` / Iris Xe, 1080p)

Because integrated laptop GPUs are memory-bandwidth-limited at full-resolution multi-pass WebGL rendering, the default **`Balanced`** preset explicitly uses three engineering trade-offs:
1. **`renderScale = 0.75`** (`1440x810` WebGL canvas upscaled smoothly to the `1920x1080` viewport while HTML/HUD overlays render at crisp native resolution).
2. **`BasicShadowMap`** (`512x512` demand-updated shadows scoped to floors, tiles, and rugs rather than per-frame full-house `PCFSoftShadowMap`).
3. **2-adjacent-room frustum portal cap** (`maxAdj = 2` adjacent visible rooms during live walking via `PORTAL_BOXES`).

Measured benchmarks on identical 4-room walks (`bedroom_1 -> living_room -> hallway -> kitchen`, MI panel open, async `/api/press` in flight; [step6_presets_perf.json](perf/step6_presets_perf.json)):

| Preset | Configuration | Visible Walk FPS / `avg` / `p95` / `max` | Visible `>25 ms` (Split: Transition / Random) | Decision |
| --- | --- | --- | --- | --- |
| **`Balanced` (Default)** | `0.75x`, `BasicShadowMap`, 2-adj cap | **`60.0 fps`** / `16.67` / **`17.1`** / `17.6 ms` | **`0 / 649` (`0.0%`)** (`0` trans, `0` random; `4` room transitions) | **Default preset** (holds `<20 ms` & `<1%` `>25 ms`) |
| **`Quality`** | `1.0x`, `SMAAPass` only, no bloom, `BasicShadowMap`, 2-adj cap | `30.14 fps` / `33.18` / `50.2` / `166.4 ms` | `236 / 327` (`72.17%`) (`30` trans, `206` random) | Behind unlock toggle + auto-disables `< 35 fps` (`needs stronger GPU`) |
| **`High`** | `1.0x`, `SMAAPass` + `UnrealBloomPass` + `1536` PCFSoft shadows | Hidden until unlocked (`auto-disables < 35 fps`) | — | Behind unlock toggle (`needs stronger GPU`) |

---

## 5. Interactive Controls & Verification Screenshots

- **Operator Movement:** `WASD` / Arrow keys, click floor, or click floor mini-map.
- **Devices & MI Panel:** Walk within `2.75 m` of a room device, click the 3D object or press `[E]` to open the 12-command ranked list, then use the 4 MI buttons (or keys `1`–`4`). When a decoded press or executed action differs from target, `#mi-mismatch-alert` displays **`Intended: X, Executed: Y`**.
- **HUD Shortcuts:** `H` toggles HUD collapse; `P` toggles Presentation Mode (permanent banner stays visible).

| View | Screenshot |
| --- | --- |
| Live Telemetry, 7 Cue Bars, Mismatch & Session Log | [step6_telemetry_cues.png](screenshots/step6_telemetry_cues.png) |
| 5-Strategy Comparison (`demo runs, not paper results`) | [step7_comparison_modal.png](screenshots/step7_comparison_modal.png) |
| Living Room Day (`Balanced`, clean TV framing) | [living_day_balanced.png](screenshots/living_day_balanced.png) |
| Living Room Presentation Mode (HUD hidden, banner intact) | [living_presentation.png](screenshots/living_presentation.png) |
| Kitchen Day (`Balanced`, island, barstools, fan) | [kitchen_day_balanced.png](screenshots/kitchen_day_balanced.png) |
| Bathroom Day (decorative zone, `"No devices here"`) | [bathroom_day_balanced.png](screenshots/bathroom_day_balanced.png) |

---

## 6. 60-Second Screen Recording Script

*(Ensure `http://127.0.0.1:8000/` is open at `1920x1080` on `Balanced`, confirming the top orange banner **"Simulated decoder and households. Not a real BCI. No patient data."** remains visible throughout.)*

- **0:00–0:08 (Banner & Honest Framing):** Point to the permanent orange top banner and explain: *"This 3D smart home is an interactive simulator of our online context-ranking engine. Nothing here is real EEG or patient data—and walking is strictly an operator tool that sets room context."*
- **0:08–0:18 (Day/Night & Operator Walk):** Click **Day (10:00)**, walk from Bedroom 1 through the Living Room and Kitchen doorway via `WASD` or the mini-map, noting Bathroom briefly displays *"No devices here"* while holding the entryway cue. Toggle **Night (22:30)** to show smooth Day/Night lightmap crossfading, curtains closing, and door locking.
- **0:18–0:36 (Simulated MI Menu, Errors & Smooth Undo):** Stand near the Bedroom 1 Bedside Lamp, click it (`[E]`), set **Simulated MI Accuracy** to ~60%, and press `Right fist = down` / `Both feet = select`. Point out a simulated misclassification showing **`Intended: X, Executed: Y`**, watch the wrong device start moving smoothly, then press **`Both fists = cancel/undo`** so it coasts cleanly back.
- **0:36–0:48 (Macros, Live Cue Weights & CSV):** Run a Scenario episode (`Sleep` or `Comfort` macro updates multiple devices across rooms) and scroll the right panel to show the **7 cue-reliability bars** updating live, press/wrong counters, undo history, and **Export CSV** (`# demo session, not paper results`).
- **0:48–1:00 (5-Strategy Comparison & Presentation Mode):** Open **Comparison**, run the 5-strategy evaluation highlighting **`demo runs, not paper results`**, close the modal, press `P` (Presentation Mode) showing the clean house with the disclaimer banner still pinned at top, and close.

---

## 7. AI Assistance Disclosure

Portions of the Blender procedural modeling/bake scripts (`demo/blender/`), FastAPI wrapper (`demo/backend/`), Three.js/Playwright benchmarking harness (`demo/frontend/`, `demo/perf/`), unit/parity tests (`demo/tests/`), and documentation in `demo/` were authored with AI coding assistance and audited against `src/bci_study/` via automated parity, banner, and immutability tests.

*(See [ASSETS.md](ASSETS.md) for verified asset/software licenses and [STATUS.md](STATUS.md) for test outputs and open risks.)*
