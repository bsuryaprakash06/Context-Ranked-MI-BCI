# DEMO_RULES.md — Non-Negotiable Honesty, Reuse, and Scope Rules

Working Title: **"Context-Ranked Motor-Imagery Smart-Home Demo (simulated)"**

All code, 3D assets, backend API endpoints, tests, screenshots, offline renders, and documentation inside `demo/` must obey these rules without exception.

---

## 1. Purpose and Separation From the Paper
- `demo/` is an interactive 3D software demonstration for presentations, mentor review, and portfolio showcasing.
- It is **not** a source of experimental results for the IEEEtran conference paper. Every number, table, and figure in the paper comes strictly from the batch pipeline scripts (`scripts/`) and saved outputs under `results/`.
- **Write-Barrier Rule:** No code, test, or script inside `demo/` may create, overwrite, or modify any file under `results/`, `src/bci_study/`, `paper/`, or `tests/`.

## 2. Scientific Honesty & Mandatory Simulation Banner
- **Permanent Banner Text:** The interactive UI, `demo/README.md`, Playwright review captures, offline Cycles stills, and walkthrough video must permanently display the exact banner text:
  > `Simulated decoder and households. Not a real BCI. No patient data.`
- Offline Blender Cycles stills and video renders must additionally carry a permanent `SIMULATION` watermark.
- **Comparison Mode Labeling:** Batch comparison outputs shown inside the demo (`fixed_menu`, `device_state_only`, `fixed_equal_weights`, `learned_multi_cue`, `oracle`) must always be visibly labeled `"demo runs, not paper results"`.
- **Motor-Imagery Boundaries:**
  - EEG cannot decode free-form thoughts. Motor imagery (MI) supplies only four discrete classes:
    - `left_fist` -> Cursor Up
    - `right_fist` -> Cursor Down
    - `both_feet` -> Select
    - `both_fists` -> Cancel / Undo
  - **Operator Walking Is Context Input Only:** Moving the 3D avatar (WASD or click-to-move) and changing room/time/temperature/light sliders are strictly **operator controls** standing in for environmental context. Never state, imply, or animate avatar movement as thought-controlled—regardless of visual realism.
  - Tongue imagery was never measured in PhysioNet EEGMMIDB and is excluded here.
- **No Unapproved Claim Changes:** Ask the team/user before altering any scientific claim. Never label renders `"photorealistic"`.

## 3. Strict Reuse of Existing `bci_study` Code & Data Boundaries
- **Import, Never Re-Implement:** `demo/backend/` must import and invoke the existing modules under `src/bci_study/` directly (`context_engine.py`, `household_sim.py`, `mi_display_eval.py`, `config.py`). Do not re-implement engine scoring, gradient updates, confusion smoothing, or scenario generation logic, and do not modify `src/bci_study/` behaviour for demo or visual convenience without explicit prior approval.
- **Frozen Parameters:** Load `selected_alpha = 0.25`, `selected_learning_rate = 0.12`, `budget = 25`, `menu_size = 12` (default; no `M = 12/16` selector), and `population_prior_reliabilities` directly from `results/step_e_frozen_config.json`, rather than `ContextEngineConfig()` defaults (`0.20`).
- **Modes & Room Mapping:** Provide **Scenario mode** (simulated households, comparison baseline) and **Free-play mode** (operator-set context, exploratory, engine learns online from operator choices; Free-play sessions are not paper evidence). Document slider thresholds (`hour_of_day`, `temp_c`, `light_pct`) explicitly as demo operator UI choices, not paper-derived. Map both bedrooms to `"bedroom"` (second labeled `"Bedroom 2"`), hallway to `"entryway"`, and treat the bathroom as decorative (`"No devices here"`, retaining the last room cue).
- **Server Binding & CORS:** Bind FastAPI strictly to `127.0.0.1` with restricted localhost CORS origins (`http://127.0.0.1:*` / `http://localhost:*` only; never wildcard `"*"`).
- **Deterministic Seeds & Parity:** Fixed random seeds are required everywhere and must be displayed on screen. Under matching seed, household, confusion matrix, and frozen hyperparameters, the demo backend must match the batch evaluator's presses and wrong executions (including scripted interactive button sequences matching `navigate_menu_episode`).
- **Held-Out Test Scope for Subject Replay (Optional Step 9):**
  - Never load raw `.edf` EEG recordings.
  - Never expose development cohort subjects (`dev_subjects`, $N_{\text{dev}}=32$) used for decoder selection or hyperparameter tuning.
  - Only sample from saved held-out test subjects (`test_subjects`, $N_{\text{test}}=73$) in `results/step_e_test_decoder_oof.npz` or their derived confusion statistics.

## 4. Non-Goals (Strictly Excluded)
- No real EEG acquisition or hardware streaming.
- No thought-controlled locomotion or continuous steering.
- No MQTT, real smart appliances, cloud hosting, or user accounts.
- No new BCI decoders, pretrained EEG foundation models, or extra engine features beyond `src/bci_study/`.
- No clinical or patient efficacy claims (PhysioNet EEGMMIDB recorded healthy volunteers).

## 5. Assets, Third-Party Licenses, Bundling, and AI Disclosure
- **No Runtime CDN:** Three.js (and compression/post-processing modules such as Draco/Meshopt/KTX2 decoders, SSAO/Bloom) must be version-pinned and bundled locally under `demo/`.
- **Virtual Environment Isolation:** Keep demo-only Python dependencies (e.g., FastAPI, Uvicorn, Playwright) in `demo/requirements-demo.txt` without altering the locked paper environment in `requirements-lock.txt`.
- **Clean Asset Provenance:** Use Blender 3D procedural/primitive geometry or verified CC0 / permissively licensed assets (e.g., Poly Haven CC0 HDRIs/textures, Quaternius/Kenney CC0 rigged avatars permitting redistribution). Record every asset's source URL, author, and license in `demo/ASSETS.md`. No brand logos or copyrighted models.
- **AI Disclosure & Git Discipline:** Disclose AI assistance in `demo/README.md`. Commit locally after each approved step using **Conventional Commits** (`CLAUDE.md`), stop at pre-specified gates (`1`, `3a`, `4`, `8`), and never push to GitHub without explicit permission.

## 6. Visual Quality & Performance Targets (Addendum)
- **Scene:** ~180–220 m² single-storey home authored cleanly via headless Blender scripts (`demo/blender/`, run with `blender -b -P`) with wall collision, navmesh/waypoint navigation, mini-map, day/night baked lightmaps/AO, and PBR textures capped at 2K; compressed GLB <= 80 MB. Commit scripts and build recipes only (do **not** commit baked textures, GLBs, videos, or `node_modules`).
- **Offline Rendering:** Use Cycles with denoising for stills only; render the 20–30 s walkthrough in Eevee or at 720p with low samples and denoising under a fixed time budget.
- **Budgets:** Target `>= 60 fps` at `1080p`, `p95` frame time `< 20 ms`, `< 10 s` local load on the presenter's laptop (not yet measured on a presentation machine; detected development CPU is `13th Gen Intel Core i5-1335U`). Default preset is `Balanced`; report measured frame rates honestly in `demo/perf/` and verify each external asset's license on its download page in `demo/ASSETS.md`.
