# Demo Status: Measured vs. Simulated, Tests, and Open Risks

Working Title: **Context-Ranked Motor-Imagery Smart-Home Demo (simulated)**  
Mandatory Banner (every mode, Presentation Mode, README, CSV export, offline stills & video):  
> `Simulated decoder and households. Not a real BCI. No patient data.`

---

## 1. What Works & Is Empirically Measured (Runtime & Offline Rendering)

### A. 3D House, Assets & Real-Time WebGL Budgets (`13th Gen Intel Core i5-1335U` / Iris Xe, `1920x1080` Edge)
- **Full 6-Zone House (`185.6 m²` net):** Bedroom 1, Living Room, Kitchen, Hallway (Entry), Decorative Bathroom (`"No devices here"`), Bedroom 2 (`"Bedroom 2"` -> `"bedroom"` cue), authored via headless Blender `5.1.0` Python scripts (`demo/blender/`) and compressed via Draco + local bundled Three.js `0.187.0` (`22.29 MB` total downloaded/loaded assets incl. lightmaps + HDRI vs `80 MB` ceiling).
- **Smoothness Parity Walk (`bedroom_1 -> living_room -> hallway -> kitchen`, MI panel open, async `/api/press` in flight; [step6_presets_perf.json](perf/step6_presets_perf.json)):**
  - **`Balanced` (Default: `renderScale = 0.75`, `BasicShadowMap`, `2`-adjacent-room cap):**
    - Visible walk (`10.80 s`, `649` samples, `roomTransitionCount = 4`): **`60.0 fps`**, `avg = 16.67 ms`, **`p95 = 17.1 ms`**, `p99 = 17.3 ms`, `max = 17.6 ms`, **`0 / 649` (`0.0%`) frames `> 25 ms`** (`0` transition spikes, `0` random spikes), `11,980` triangles, `71` draw calls, `9` presses in flight.
    - Headless walk (`10.81 s`, `649` samples, `roomTransitionCount = 4`): **`60.0 fps`**, `avg = 16.67 ms`, **`p95 = 17.0 ms`**, `p99 = 17.3 ms`, `max = 17.6 ms`, **`0 / 649` (`0.0%`) frames `> 25 ms`**.
  - **`Quality` (`renderScale = 1.0`, `SMAAPass` only, no bloom, `BasicShadowMap`, `2`-adjacent-room cap):**
    - Visible walk (`10.82 s`, `327` samples, `roomTransitionCount = 4`): `30.14 fps`, `avg = 33.18 ms`, `p95 = 50.2 ms`, `p99 = 100.1 ms`, `max = 166.4 ms`, **`236 / 327` (`72.17%`) frames `> 25 ms`** (`30` transition, `206` random). Fails `< 20 ms` / `< 25 ms` integrated GPU budget, so `Quality` sits between `Balanced` (default) and `High (needs stronger GPU)`.
  - **`High (needs stronger GPU)`:** Hidden behind unlock checkbox and auto-disables to `Balanced` if rolling 45-frame average drops `< 35 fps`.

### B. Interactive Features, Backend Wrap & UI Verification
- **Strict Code Reuse:** `demo/backend/session.py` imports `bci_study` (`context_engine.py`, `household_sim.py`, `mi_display_eval.py`, `config.py`) directly and loads `selected_alpha = 0.25`, `selected_learning_rate = 0.12`, `budget = 25`, `menu_size = 12`, and `population_prior_reliabilities` from [step_e_frozen_config.json](../results/step_e_frozen_config.json).
- **Simulated MI Mismatch & Undo Physics:** Displays `"Intended: X, Executed: Y"` whenever decoded MI press or executed command differs from target (`#mi-mismatch-alert`); wrong executions drive the wrong 3D device, and `both_fists` (`Cancel/Undo`) smoothly reverses from the in-flight pose without jumps.
- **Macros & Multi-Room Sync:** `Comfort`, `Sleep`, and `Away` update lights, curtains, AC louvres, TV, and front door lock across rooms.
- **Telemetry, Logs & Comparison Mode:** Displays 7 live cue-reliability bars, press/wrong/undo counters, undo history, session log, CSV export (`/api/export_csv`, never writes to `results/`, header `# demo session, not paper results | Simulated decoder and households. Not a real BCI. No patient data.`), and 5-strategy comparison modal (`"demo runs, not paper results"` calling `simulate_household` & `evaluate_subject_on_household`).

### C. Watermarked Offline Renders (`demo/renders/`, Git-Ignored)
Metrics recorded verbatim in [offline_render_report.json](perf/offline_render_report.json):
- **Baseline 16 Cycles Stills (`1920x1080`, `16` samples, `OPENIMAGEDENOISE`):** `16 / 16` completed (`939.53 s` total).
- **4 High-Sample Cycles Stills (`1920x1080`, `96` samples, `OPENIMAGEDENOISE`):** `4 / 4` completed (`1353.42 s` total: `bedroom1_01_overview_day.png` `349.02 s`, `kitchen_01_overview_day.png` `392.77 s`, `living_03_cinema_night.png` `290.64 s`, `bedroom2_03_bedside_night.png` `320.99 s`).
- **30 fps Full-HD Walkthrough (`1920x1080`, `BLENDER_EEVEE`, `30 fps`, `20.0 s`, `4` TAA samples):** `600 / 600` frames completed (resumed after `1500 s` budget cleanly finished at frame `593`), `frame_render_seconds_accum = 1575.13 s` (incl. `35.42 s` 3-frame probe), `encode_seconds = 52.06 s` -> `renders/walkthrough_1080p_30fps.mp4` (`7,146,166` bytes). *(Prior `18 fps` `720p` `24.0 s` `432`-frame walkthrough `renders/walkthrough_720p.mp4` also retained locally).*

---

## 2. What Is Simulated & What Is Mocked / Operator-Only

| Component | Status | Notes |
| --- | --- | --- |
| MI decoder presses (`left_fist`, `right_fist`, `both_feet`, `both_fists`) | **Simulated** | Multinomial draws from uniform `25%–95%` confusion matrix (`uniform_accuracy_cm`) matching batch evaluator; zero real EEG streaming |
| Household episodes & 6 scenarios (`stationary_heterogeneous`, `abrupt_drift`, etc.) | **Simulated** | Generated by `src/bci_study/household_sim.py` |
| Avatar movement (`WASD` / floor click / mini-map) | **Operator Input Only** | Sets physical room cue; **never** thought-controlled |
| Free-play environment sliders (`hour_of_day`, `temp_c`, `light_pct`) | **Operator Input Only** | Demo-chosen discretization thresholds in `discretizer.py`; Free-play runs are exploratory and **not paper evidence** |
| Smart-home devices (lamps, fans, ACs, curtains, TV, door lock) | **Mocked Virtual Objects** | 3D Blender/Three.js rigs; zero MQTT, zero real hardware |
| Decorative Bathroom (`Bathroom`) | **Mocked / Empty Zone** | Displays `"No devices here"` and retains previous room cue |
| Held-out Test Subject Replay Mode (Optional Step 9) | **Not Built Yet** | Backend `_load_heldout_subject_counts` guard (rejecting Dev `N=32` subjects) implemented & parity-tested; UI selector deferred to optional Step 9 |
| Auto-run safety rule, tongue cancel, ErrP, consumer headset / clinical claims | **Not Built / Excluded** | Out of scope per [DEMO_RULES.md](DEMO_RULES.md) |

---

## 3. Automated Tests Run & Exact Outputs

1. **Frontend Fake-Clock Animation Physics & Backend State Sync (Sandbox):**
   - Command: `npm --prefix demo/frontend test` (`node --test tests/*.test.mjs`)
   - Result: **4 passed, 0 failed** (`lamp fade monotonic reversal`, `ceiling fan inertia C1 continuity`, `curtains/AC/TV/lock mid-motion reversal`, `wrong command, undo, dim/comfort, macros across rooms`).
2. **Backend API, Frozen Step E Parity, Results Write-Barrier & Paper Suite (Sandbox):**
   - Command: `.\.venv\Scripts\pytest.exe -v demo\tests\ tests\`
   - Result: **23 passed, 0 failed** (`1` pre-existing `StarletteDeprecationWarning`; includes 3-seed bit-for-bit parity vs `navigate_menu_episode`, 5-strategy parity vs `evaluate_subject_on_household`, CSV header/columns, CORS/`127.0.0.1` binding, Dev-subject guard, and SHA-256 `results/` write-barrier check).
3. **Live Browser UI & Interaction Suite (Microsoft Edge, Outside Sandbox):**
   - Command: `.\.venv\Scripts\pytest.exe -v demo\perf\test_step4_browser_ui.py`
   - Result: **7 passed, 0 failed** (`test_banner_in_all_modes_and_presentation`, `test_high_preset_hidden_until_unlocked_and_auto_disables`, `test_bathroom_has_no_devices_and_keeps_last_cue`, `test_ranked_panel_appears_only_near_devices_and_mi_buttons_work`, `test_step5_wrong_command_undo_and_macro_visuals`, `test_step6_cue_bars_counters_logs_and_csv_header`, `test_step7_comparison_modal_runs_5_strategies_with_label`).
4. **Smoothness & Preset Comparison Benchmark (Microsoft Edge, Outside Sandbox):**
   - Command: `.\.venv\Scripts\python.exe demo\perf\measure_step6.py`
   - Result: **Exit 0**, outputs saved to [step6_presets_perf.json](perf/step6_presets_perf.json).

---

## 4. Open Risks

1. **Presenter Laptop Verification & On-Battery Performance Pending:** All real-time WebGL measurements ran plugged in (`Windows Overlay: Best performance`) on `13th Gen Intel Core i5-1335U` / Iris Xe. Target presenting laptop specs (`TODO` in `DEMO_RULES.md`) and on-battery thermal throttling must be verified on the presenter's machine before demo day (use watermarked `walkthrough_1080p_30fps.mp4` as offline fallback if needed).
2. **`Quality` / `High` Presets Exceed Integrated GPU Frame Budget:** `Quality` (`1.0x SMAA only`, `p95 = 50.2 ms`) and `High` (`p95 >> 25 ms`) do not hold `60 fps` on Iris Xe iGPUs; presenters without discrete GPUs must keep the default **`Balanced`** preset (`0.75x`, `BasicShadowMap`, 2-adjacent-room cap).
3. **Working-Tree Commit Pending Step 8 Approval:** Step 5 changes are committed locally at `af0fcae`, whereas Steps 6–8 modifications + `.gitignore` update (`demo/renders/`) remain uncommitted in the working tree awaiting approval (sandboxed `git add` fails on `.git/index.lock` permissions).
4. **Fresh Clone Asset Rebuild Required:** `demo/blender/baked/*.png`, `demo/frontend/public/assets/*.glb`, `demo/assets_src/`, `demo/renders/`, `node_modules/`, and `demo/frontend/dist/` are Git-ignored and must be rebuilt locally before launching `demo/run_demo.py`.
