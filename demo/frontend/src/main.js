import { HouseMinimap } from './minimap.js';
import { resolveInitialPreset } from './presets.js';
import { HouseSceneController } from './scene.js';

const el = {
  canvas: document.getElementById('scene-canvas'),
  loadingOverlay: document.getElementById('loading-overlay'),
  loadingTitle: document.getElementById('loading-title'),
  loadingStatus: document.getElementById('loading-status'),
  loadingHelp: document.getElementById('loading-help'),
  controlPanel: document.getElementById('control-panel'),
  collapsedSummary: document.getElementById('collapsed-summary'),
  collapsedRoom: document.getElementById('collapsed-room'),
  collapsedCue: document.getElementById('collapsed-cue'),
  btnCollapseHud: document.getElementById('btn-collapse-hud'),
  btnPresentation: document.getElementById('btn-presentation'),
  btnExitPresentation: document.getElementById('btn-exit-presentation'),
  minimapCanvas: document.getElementById('minimap-canvas'),
  modeSelect: document.getElementById('mode-select'),
  modeBadge: document.getElementById('mode-badge'),
  strategySelect: document.getElementById('strategy-select'),
  optOracleStrategy: document.getElementById('opt-oracle-strategy'),
  scenarioSelect: document.getElementById('scenario-select'),
  inputSeed: document.getElementById('input-seed'),
  btnResetSession: document.getElementById('btn-reset-session'),
  btnOpenComparison: document.getElementById('btn-open-comparison'),
  bannerSeedBadge: document.getElementById('banner-seed-badge'),
  sliderAccuracy: document.getElementById('slider-accuracy'),
  valAccuracy: document.getElementById('val-accuracy'),
  seedReadout: document.getElementById('seed-readout'),
  presetSelect: document.getElementById('preset-select'),
  optQualityPreset: document.getElementById('opt-quality-preset'),
  optHighPreset: document.getElementById('opt-high-preset'),
  chkUnlockHigh: document.getElementById('chk-unlock-high'),
  presetWarning: document.getElementById('preset-warning'),
  sliderHour: document.getElementById('slider-hour'),
  sliderTemp: document.getElementById('slider-temp'),
  sliderLight: document.getElementById('slider-light'),
  valHour: document.getElementById('val-hour'),
  valTemp: document.getElementById('val-temp'),
  valLight: document.getElementById('val-light'),
  cueTime: document.getElementById('cue-time'),
  cueTemp: document.getElementById('cue-temp'),
  cueLight: document.getElementById('cue-light'),
  cueRoom: document.getElementById('cue-room'),
  roomLabel: document.getElementById('room-label'),
  noDevicesNotice: document.getElementById('no-devices-notice'),
  deviceControls: document.getElementById('device-controls'),
  targetCmd: document.getElementById('target-cmd'),
  targetRank: document.getElementById('target-rank'),
  btnLamp: document.getElementById('btn-lamp'),
  btnFan: document.getElementById('btn-fan'),
  btnTv: document.getElementById('btn-tv'),
  btnAc: document.getElementById('btn-ac'),
  btnCurtains: document.getElementById('btn-curtains'),
  btnLock: document.getElementById('btn-lock'),
  btnDay: document.getElementById('btn-day'),
  btnNight: document.getElementById('btn-night'),
  proximityPrompt: document.getElementById('proximity-prompt'),
  proximityText: document.getElementById('proximity-text'),
  btnOpenNearby: document.getElementById('btn-open-nearby'),
  miPanel: document.getElementById('mi-panel'),
  miDeviceTitle: document.getElementById('mi-device-title'),
  miTargetCmd: document.getElementById('mi-target-cmd'),
  miTargetRank: document.getElementById('mi-target-rank'),
  miPresses: document.getElementById('mi-presses'),
  miBudget: document.getElementById('mi-budget'),
  miUndoAlert: document.getElementById('mi-undo-alert'),
  miMismatchAlert: document.getElementById('mi-mismatch-alert'),
  undoCmdName: document.getElementById('undo-cmd-name'),
  rankedList: document.getElementById('ranked-list'),
  miFeedback: document.getElementById('mi-feedback'),
  btnCloseMi: document.getElementById('btn-close-mi'),
  btnNextEpisode: document.getElementById('btn-next-episode'),
  miBtns: Array.from(document.querySelectorAll('.mi-btn')),
  statPresses: document.getElementById('stat-presses'),
  statWrong: document.getElementById('stat-wrong'),
  statUndone: document.getElementById('stat-undone'),
  statCompleted: document.getElementById('stat-completed'),
  cueBarsWrap: document.getElementById('cue-bars-wrap'),
  undoHistoryList: document.getElementById('undo-history-list'),
  sessionLogList: document.getElementById('session-log-list'),
  btnExportCsv: document.getElementById('btn-export-csv'),
  comparisonModal: document.getElementById('comparison-modal'),
  btnCloseComparison: document.getElementById('btn-close-comparison'),
  cmpDemoLabel: document.getElementById('cmp-demo-label'),
  cmpScenario: document.getElementById('cmp-scenario'),
  cmpSeed: document.getElementById('cmp-seed'),
  cmpEpisodes: document.getElementById('cmp-episodes'),
  btnRunComparison: document.getElementById('btn-run-comparison'),
  cmpStatus: document.getElementById('cmp-status'),
  cmpTableBody: document.getElementById('cmp-table-body'),
  perfPreset: document.getElementById('perf-preset'),
  perfFps: document.getElementById('perf-fps'),
  perfP95: document.getElementById('perf-p95'),
  perfP99: document.getElementById('perf-p99'),
  perfMax: document.getElementById('perf-max'),
  perfAvg: document.getElementById('perf-avg'),
  perfLoad: document.getElementById('perf-load'),
  perfTris: document.getElementById('perf-tris'),
  perfCalls: document.getElementById('perf-calls'),
  perfCulled: document.getElementById('perf-culled'),
  perfVram: document.getElementById('perf-vram'),
  perfGt25: document.getElementById('perf-gt25'),
};

let currentMode = 'free_play';
let currentState = null;
let pressInFlight = false;
let syncTimer = null;
let pendingVisualSync = false;
let pendingApplyRaf = 0;
let queuedBackendState = null;
let queuedVisualMeta = { isInitial: false, fromPatch: false };

const _textCache = new WeakMap();
const _toggleCache = new WeakMap();
const _hiddenCache = new WeakMap();
const _rankedSlots = [];
const _cueBarSlots = [];
let _lastUndoKey = '';
let _lastLogKey = '';

const CUE_LABELS = [
  ['room', 'Room'],
  ['time_of_day', 'Time'],
  ['device_states', 'Dev State'],
  ['activity', 'Activity'],
  ['light', 'Light'],
  ['temperature', 'Temp'],
  ['last_command', 'Last Cmd'],
];

const STRATEGY_LABELS = {
  fixed_menu: 'Fixed Menu',
  device_state_only: 'Device State Only',
  fixed_equal_weights: 'Fixed Equal Weights',
  learned_multi_cue: 'Learned Multi-Cue',
  oracle: 'Oracle (Upper Bound)',
};

function setText(node, text) {
  const s = String(text);
  if (_textCache.get(node) === s) return;
  _textCache.set(node, s);
  node.textContent = s;
}

function setToggle(btn, active, text) {
  const prev = _toggleCache.get(btn);
  const act = Boolean(active);
  const lbl = String(text);
  if (prev && prev.act === act && prev.lbl === lbl) return;
  _toggleCache.set(btn, { act, lbl });
  btn.classList.toggle('active', act);
  btn.textContent = lbl;
}

function setHidden(node, hidden) {
  const flag = Boolean(hidden);
  if (_hiddenCache.get(node) === flag) return;
  _hiddenCache.set(node, flag);
  node.classList.toggle('hidden', flag);
}

function initRankedListDom(menuSize = 12) {
  if (_rankedSlots.length > 0) return;
  const frag = document.createDocumentFragment();
  for (let i = 0; i < menuSize; i += 1) {
    const li = document.createElement('li');
    li.className = 'ranked-item';

    const left = document.createElement('span');
    left.className = 'rank-name';
    const labelSpan = document.createElement('span');
    const badgeSpan = document.createElement('span');
    badgeSpan.className = 'macro-badge hidden';
    badgeSpan.textContent = 'MACRO';
    left.appendChild(labelSpan);
    left.appendChild(badgeSpan);

    const right = document.createElement('span');
    right.className = 'rank-score';

    li.appendChild(left);
    li.appendChild(right);
    frag.appendChild(li);

    _rankedSlots.push({
      li,
      labelSpan,
      badgeSpan,
      right,
      clsKey: '',
      labelText: '',
      isMacro: false,
      scoreText: '',
    });
  }
  el.rankedList.innerHTML = '';
  el.rankedList.appendChild(frag);
}

function initCueBarsDom() {
  if (_cueBarSlots.length > 0 || !el.cueBarsWrap) return;
  const frag = document.createDocumentFragment();
  for (const [key, label] of CUE_LABELS) {
    const row = document.createElement('div');
    row.className = 'cue-bar-row';
    const lblSpan = document.createElement('span');
    lblSpan.textContent = label;
    const track = document.createElement('div');
    track.className = 'cue-bar-track';
    const fill = document.createElement('div');
    fill.className = 'cue-bar-fill';
    track.appendChild(fill);
    const valSpan = document.createElement('span');
    valSpan.className = 'cue-bar-val';
    valSpan.textContent = '0.50';
    row.appendChild(lblSpan);
    row.appendChild(track);
    row.appendChild(valSpan);
    frag.appendChild(row);
    _cueBarSlots.push({ key, fill, valSpan, pctStr: '', valStr: '' });
  }
  el.cueBarsWrap.innerHTML = '';
  el.cueBarsWrap.appendChild(frag);
}

function renderCueBarsAndTelemetry(state) {
  if (!state) return;
  initCueBarsDom();
  const rel = state.reliabilities || {};
  for (const slot of _cueBarSlots) {
    const r = Math.max(0, Math.min(1, Number(rel[slot.key] ?? 0.5)));
    const pctStr = `${Math.round(r * 100)}%`;
    const valStr = r.toFixed(2);
    if (slot.pctStr !== pctStr) {
      slot.pctStr = pctStr;
      slot.fill.style.width = pctStr;
    }
    if (slot.valStr !== valStr) {
      slot.valStr = valStr;
      slot.valSpan.textContent = valStr;
    }
  }

  const nav = state.navigation || {};
  const tot = state.totals || {};
  setText(el.statPresses, `${nav.presses ?? 0}/${nav.budget ?? 25} (${tot.presses ?? 0})`);
  setText(el.statWrong, tot.wrong_executions ?? 0);
  setText(el.statUndone, tot.undone_executions ?? 0);
  setText(el.statCompleted, `${tot.completed_episodes ?? 0}/${tot.episodes_finished ?? 0}`);

  const undoTail = Array.isArray(state.undo_history) ? state.undo_history.slice(-5).reverse() : [];
  const undoKey = JSON.stringify(undoTail);
  if (undoKey !== _lastUndoKey && el.undoHistoryList) {
    _lastUndoKey = undoKey;
    el.undoHistoryList.innerHTML = '';
    if (undoTail.length === 0) {
      const li = document.createElement('li');
      li.className = 'small-muted';
      li.textContent = 'No undo events yet.';
      el.undoHistoryList.appendChild(li);
    } else {
      for (const u of undoTail) {
        const li = document.createElement('li');
        li.textContent = `ep${u.episode_idx + 1} p${u.press_number}: ${u.event} (${u.command})`;
        el.undoHistoryList.appendChild(li);
      }
    }
  }

  const logTail = Array.isArray(state.recent_log) ? state.recent_log.slice(-6).reverse() : [];
  const logKey = JSON.stringify(logTail);
  if (logKey !== _lastLogKey && el.sessionLogList) {
    _lastLogKey = logKey;
    el.sessionLogList.innerHTML = '';
    if (logTail.length === 0) {
      const li = document.createElement('li');
      li.className = 'small-muted';
      li.textContent = 'No MI presses recorded yet.';
      el.sessionLogList.appendChild(li);
    } else {
      for (const item of logTail) {
        const li = document.createElement('li');
        const mark = item.correct ? 'OK' : 'ERR';
        const execSuffix = item.executed_command ? ` -> ${item.executed_command}` : '';
        li.textContent = `ep${item.episode_idx + 1} p${item.press_number} [${mark}] ${item.intended_class} -> ${item.decoded_class}${execSuffix}`;
        el.sessionLogList.appendChild(li);
      }
    }
  }
}

function discretizeLocal(hour, temp, light) {
  const h = ((hour % 24) + 24) % 24;
  let timeCue = 'night';
  if (h >= 5 && h < 12) timeCue = 'morning';
  else if (h >= 12 && h < 17) timeCue = 'afternoon';
  else if (h >= 17 && h < 21) timeCue = 'evening';
  const tempCue = temp < 20 ? 'cool' : temp <= 25 ? 'comfortable' : 'warm';
  const lightCue = light < 25 ? 'dark' : light <= 65 ? 'dim' : 'bright';
  return { timeCue, tempCue, lightCue };
}

function renderRankedList(state) {
  if (!state || !Array.isArray(state.ranked_commands)) return;
  initRankedListDom(state.ranked_commands.length || 12);

  const items = state.ranked_commands;
  for (let i = 0; i < _rankedSlots.length; i += 1) {
    const slot = _rankedSlots[i];
    const item = items[i];
    if (!item) {
      setHidden(slot.li, true);
      continue;
    }
    const cls = `ranked-item${item.is_cursor ? ' is-cursor' : ''}${item.is_target ? ' is-target' : ''}`;
    if (slot.clsKey !== cls) {
      slot.clsKey = cls;
      slot.li.className = cls;
    }
    const lbl = `#${item.display_rank} ${item.name}`;
    if (slot.labelText !== lbl) {
      slot.labelText = lbl;
      slot.labelSpan.textContent = lbl;
    }
    const macro = Boolean(item.is_macro);
    if (slot.isMacro !== macro) {
      slot.isMacro = macro;
      slot.badgeSpan.classList.toggle('hidden', !macro);
    }
    const sc = item.score.toFixed(2);
    if (slot.scoreText !== sc) {
      slot.scoreText = sc;
      slot.right.textContent = sc;
    }
  }
}

function applyBackendStateImmediate(state, controller, visualMeta = { isInitial: false, fromPatch: false }) {
  if (!state) return;
  currentState = state;
  currentMode = state.mode;
  if (el.modeSelect.value !== state.mode) el.modeSelect.value = state.mode;
  setText(
    el.modeBadge,
    state.mode === 'free_play' ? 'Free-play (Exploratory)' : 'Scenario (Simulated Household)',
  );
  setText(el.seedReadout, state.seed);
  setText(el.bannerSeedBadge, `Seed: ${state.seed} | ${state.strategy} | Full 6-Room House`);
  if (el.inputSeed && document.activeElement !== el.inputSeed) el.inputSeed.value = String(state.seed);
  if (el.strategySelect && el.strategySelect.value !== state.strategy) el.strategySelect.value = state.strategy;
  if (el.scenarioSelect && el.scenarioSelect.value !== state.scenario) el.scenarioSelect.value = state.scenario;
  setText(el.targetCmd, state.target_command);
  setText(el.targetRank, state.target_rank + 1);
  setText(el.miTargetCmd, state.target_command);
  setText(el.miTargetRank, state.target_rank + 1);
  setText(el.miPresses, state.navigation.presses);
  setText(el.miBudget, state.navigation.budget);

  const info = controller.getActiveRoomInfo();
  setText(el.cueRoom, info.hasDevices ? state.cue_values.room : `${state.cue_values.room} (kept)`);
  setText(el.cueTime, state.cue_values.time_of_day);
  setText(el.cueTemp, state.cue_values.temperature);
  setText(el.cueLight, state.cue_values.light);

  const isScenario = state.mode === 'scenario';
  el.sliderHour.disabled = isScenario;
  el.sliderTemp.disabled = isScenario;
  el.sliderLight.disabled = isScenario;
  if (el.scenarioSelect) el.scenarioSelect.disabled = !isScenario;
  if (el.optOracleStrategy) {
    el.optOracleStrategy.hidden = !isScenario;
    el.optOracleStrategy.disabled = !isScenario;
  }
  if (visualMeta.isInitial && state.decoder && typeof state.decoder.accuracy === 'number') {
    const accPct = Math.max(25, Math.min(95, Math.round(state.decoder.accuracy * 100)));
    el.sliderAccuracy.value = String(accPct);
    setText(el.valAccuracy, accPct);
  }
  if (isScenario) {
    el.sliderHour.value = String(state.sliders.hour_of_day);
    el.sliderTemp.value = String(state.sliders.temp_c);
    el.sliderLight.value = String(state.sliders.light_pct);
    setText(el.valHour, Number(state.sliders.hour_of_day).toFixed(1));
    setText(el.valTemp, Number(state.sliders.temp_c).toFixed(1));
    setText(el.valLight, Math.round(state.sliders.light_pct));
    controller.setHourOfDay(state.sliders.hour_of_day);
  }

  setHidden(el.miUndoAlert, !state.navigation.pending_undo);
  setText(el.undoCmdName, state.navigation.pending_wrong_cmd || '-');
  setHidden(el.btnNextEpisode, !state.navigation.episode_finished);

  const ev = state.last_press_event;
  if (el.miMismatchAlert) {
    if (state.navigation.presses > 0 && ev && (!ev.correct || ev.wrong_execution)) {
      let mismatchMsg;
      if (ev.wrong_execution && ev.executed_command) {
        const tgt = ev.target_command || state.target_command;
        const miNote = !ev.correct ? ` (MI: ${ev.intended_class} -> ${ev.decoded_class})` : '';
        mismatchMsg = `Intended: ${tgt}, Executed: ${ev.executed_command}${miNote}`;
      } else {
        mismatchMsg = `Intended: ${ev.intended_class} (${ev.intended_nav}), Executed: ${ev.decoded_class} (${ev.decoded_nav})`;
      }
      setText(el.miMismatchAlert, mismatchMsg);
      setHidden(el.miMismatchAlert, false);
    } else {
      setHidden(el.miMismatchAlert, true);
    }
  }

  renderRankedList(state);
  renderCueBarsAndTelemetry(state);

  const shouldApplyVisuals = Boolean(
    visualMeta.isInitial ||
      visualMeta.fromPatch ||
      isScenario ||
      (ev && (ev.executed_command || ev.undo_event === 'undone')),
  );
  if (shouldApplyVisuals) {
    controller.applyDeviceVisuals(state.device_visuals, ev, visualMeta.isInitial);
  }
  refreshDeviceButtons(controller);
}

function scheduleBackendStateApply(state, controller, visualMeta = { isInitial: false, fromPatch: false }) {
  queuedBackendState = state;
  queuedVisualMeta = {
    isInitial: queuedVisualMeta.isInitial || Boolean(visualMeta.isInitial),
    fromPatch: queuedVisualMeta.fromPatch || Boolean(visualMeta.fromPatch),
  };
  if (pendingApplyRaf) return;
  pendingApplyRaf = requestAnimationFrame(() => {
    pendingApplyRaf = 0;
    const st = queuedBackendState;
    const vm = queuedVisualMeta;
    queuedBackendState = null;
    queuedVisualMeta = { isInitial: false, fromPatch: false };
    applyBackendStateImmediate(st, controller, vm);
  });
}

function refreshDeviceButtons(controller) {
  const info = controller.getActiveRoomInfo();
  setText(el.roomLabel, info.label);
  setText(el.collapsedRoom, info.label);
  setText(el.collapsedCue, info.hasDevices ? info.cueRoom : `${info.cueRoom} (no devices)`);

  setHidden(el.noDevicesNotice, info.hasDevices);
  setHidden(el.deviceControls, !info.hasDevices);

  const lampPct = Math.round(controller.lampLevel * 100);
  const lampTxt = controller.lampOn ? (lampPct < 80 ? `Lamp: ${lampPct}%` : 'Lamp: ON') : 'Lamp: OFF';
  setToggle(el.btnLamp, controller.lampOn, lampTxt);
  setToggle(el.btnFan, controller.fanOn, `Fan: ${controller.fanOn ? 'ON' : 'OFF'}`);
  setToggle(el.btnTv, controller.tvOn, `TV: ${controller.tvOn ? 'ON' : 'OFF'}`);
  setToggle(el.btnAc, controller.acOn, `AC: ${controller.acOn ? 'Swing' : 'Shut'}`);
  setToggle(el.btnCurtains, controller.curtainsOpen > 0.5, `Curtains: ${controller.curtainsOpen > 0.5 ? 'Open' : 'Closed'}`);
  setToggle(el.btnLock, controller.doorLocked, `Lock: ${controller.doorLocked ? 'Locked' : 'Open'}`);
}

function syncProximityUi(controller) {
  const near = controller.nearbyDevice;
  const sel = controller.selectedDevice;
  if (sel) {
    setHidden(el.miPanel, false);
    setText(el.miDeviceTitle, `${sel.label} (${controller.getActiveRoomInfo().label})`);
    setHidden(el.proximityPrompt, true);
  } else {
    setHidden(el.miPanel, true);
    if (near && controller.currentRoom !== 'bathroom') {
      setHidden(el.proximityPrompt, false);
      setText(el.proximityText, `Near ${near.label} (${near.distance.toFixed(1)} m) — Click 3D device or [E]`);
    } else {
      setHidden(el.proximityPrompt, true);
    }
  }
}

function setHudCollapsed(collapsed) {
  el.controlPanel.classList.toggle('collapsed', collapsed);
  setHidden(el.collapsedSummary, !collapsed);
  setText(el.btnCollapseHud, collapsed ? 'Expand' : 'Hide');
}

function setPresentationMode(active) {
  document.body.classList.toggle('presentation-mode', active);
  setHidden(el.btnExitPresentation, !active);
}

function buildDevicePatchFromController(controller) {
  return {
    lamp_level: controller.lampLevel,
    fan_on: controller.fanOn,
    ac_on: controller.acOn,
    curtains_open: controller.curtainsOpen,
    tv_on: controller.tvOn,
    door_locked: controller.doorLocked,
  };
}

function scheduleContextSync(controller, extraFields = {}, isVisualPatch = false) {
  const hour = parseFloat(el.sliderHour.value);
  const temp = parseFloat(el.sliderTemp.value);
  const light = parseFloat(el.sliderLight.value);
  const acc = parseFloat(el.sliderAccuracy.value) / 100.0;
  const info = controller.getActiveRoomInfo();

  setText(el.valHour, hour.toFixed(1));
  setText(el.valTemp, temp.toFixed(1));
  setText(el.valLight, Math.round(light));
  setText(el.valAccuracy, Math.round(acc * 100));
  setText(el.cueRoom, info.hasDevices ? info.cueRoom : `${info.cueRoom} (kept)`);

  const cues = discretizeLocal(hour, temp, light);
  setText(el.cueTime, cues.timeCue);
  setText(el.cueTemp, cues.tempCue);
  setText(el.cueLight, cues.lightCue);
  controller.setHourOfDay(hour);

  if (isVisualPatch) pendingVisualSync = true;
  if (syncTimer) clearTimeout(syncTimer);
  syncTimer = setTimeout(async () => {
    const useVisualPatch = pendingVisualSync;
    pendingVisualSync = false;
    try {
      const payload =
        currentMode === 'scenario'
          ? { accuracy: acc }
          : {
              room: info.backendRoomKey,
              hour_of_day: hour,
              temp_c: temp,
              light_pct: light,
              accuracy: acc,
              ...(useVisualPatch ? { device_visuals_patch: buildDevicePatchFromController(controller) } : {}),
              ...extraFields,
            };
      const res = await fetch('/api/set_context', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) return;
      const state = await res.json();
      scheduleBackendStateApply(state, controller, { isInitial: false, fromPatch: useVisualPatch });
    } catch {
      // Keep render loop independent if backend offline
    }
  }, 50);
}

async function sendMiPress(action, controller) {
  if (pressInFlight) return;
  pressInFlight = true;
  try {
    const res = await fetch('/api/press', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setText(el.miFeedback, err.detail || 'Press ignored (episode finished; click Next Episode).');
      return;
    }
    const state = await res.json();
    scheduleBackendStateApply(state, controller, { isInitial: false, fromPatch: false });
    const ev = state.last_press_event;
    if (ev) {
      const status = ev.correct ? 'MATCH' : `MISCLASSIFIED -> ${ev.decoded_class} (${ev.decoded_nav})`;
      const execTxt = ev.executed_command ? ` | Exec: ${ev.executed_command}` : '';
      const undoTxt = ev.undo_event === 'undone' ? ' [UNDONE]' : '';
      setText(el.miFeedback, `Sent ${ev.intended_class} (${ev.intended_nav}): ${status}${execTxt}${undoTxt}`);
    }
  } catch {
    setText(el.miFeedback, 'Backend unreachable.');
  } finally {
    pressInFlight = false;
  }
}

function updatePerfOverlayDom(controller) {
  const m = controller.getPerfMetrics();
  setText(el.perfPreset, m.preset);
  setText(el.perfFps, m.fps.toFixed(1));
  setText(el.perfP95, m.p95Ms.toFixed(1));
  setText(el.perfP99, m.p99Ms.toFixed(1));
  setText(el.perfMax, m.maxMs.toFixed(1));
  setText(el.perfAvg, m.avgMs.toFixed(1));
  setText(el.perfLoad, (m.loadMs / 1000).toFixed(2));
  setText(el.perfTris, m.triangles);
  setText(el.perfCalls, m.calls);
  setText(el.perfCulled, `${m.culledRooms}/${m.totalRooms}`);
  setText(el.perfVram, m.vramMb.toFixed(1));
  setText(el.perfGt25, m.framesOver25MsCount);
}

function showMissingAssetsHelp(assetStatus, errMsg = '') {
  if (el.loadingOverlay) {
    el.loadingOverlay.classList.add('is-error');
    setHidden(el.loadingOverlay, false);
  }
  if (el.loadingTitle) {
    setText(el.loadingTitle, '3D Demo Assets Not Found (Cannot Render House)');
  }
  const missingCount = assetStatus?.missing_count ?? '?';
  const totalReq = assetStatus?.total_required ?? 21;
  const subTxt = assetStatus
    ? `Missing ${missingCount} of ${totalReq} built files (GLBs, baked lightmaps, or CC0 HDRI) under ${assetStatus.active_root}. Git clones exclude binary assets (.gitignore).`
    : `Failed to load built 3D assets (${errMsg || 'network or 404 error'}). Git clones exclude binary assets (.gitignore).`;
  setText(el.loadingStatus, subTxt);

  if (el.loadingHelp) {
    el.loadingHelp.innerHTML = '';
    const steps = Array.isArray(assetStatus?.instructions)
      ? assetStatus.instructions
      : [
          'Option 1 (Release Zip): Download bci-demo-assets-v1.zip, extract into demo/frontend/public/, then run `npm --prefix demo/frontend run build`.',
          'Option 2 (Rebuild in Blender 5.1+): Run `blender -b -P demo/blender/fetch_assets.py`, `build_house.py`, `build_avatar.py`, then `npm --prefix demo/frontend run build`.',
          'Restart `python demo/run_demo.py` and reload http://127.0.0.1:8000/ (see demo/README.md).',
        ];
    for (const s of steps) {
      const p = document.createElement('p');
      p.textContent = s;
      el.loadingHelp.appendChild(p);
    }
    if (Array.isArray(assetStatus?.missing) && assetStatus.missing.length > 0) {
      const pre = document.createElement('pre');
      const preview = assetStatus.missing.slice(0, 6).join(', ');
      const suffix = assetStatus.missing.length > 6 ? `, ... (+${assetStatus.missing.length - 6} more)` : '';
      pre.textContent = `Missing sample: ${preview}${suffix}`;
      el.loadingHelp.appendChild(pre);
    }
    setHidden(el.loadingHelp, false);
  }
}

async function bootstrap() {
  const params = new URLSearchParams(window.location.search);
  const presetParam = (params.get('preset') || '').trim().toLowerCase();
  const unlockParam =
    params.get('unlock_high') === '1' ||
    params.get('unlock_gpu') === '1' ||
    presetParam === 'high' ||
    presetParam === 'quality';
  if (unlockParam) {
    el.chkUnlockHigh.checked = true;
    if (el.optQualityPreset) {
      el.optQualityPreset.hidden = false;
      el.optQualityPreset.disabled = false;
    }
    el.optHighPreset.hidden = false;
    el.optHighPreset.disabled = false;
  }

  const initialPreset = resolveInitialPreset();
  const isGpuPreset = initialPreset === 'High' || initialPreset === 'Quality';
  el.presetSelect.value = unlockParam || !isGpuPreset ? initialPreset : 'Balanced';

  const hourParam = params.get('hour');
  if (hourParam !== null && !Number.isNaN(parseFloat(hourParam))) {
    el.sliderHour.value = hourParam;
  }
  if (params.get('hud') === 'collapsed') setHudCollapsed(true);
  if (params.get('presentation') === '1') setPresentationMode(true);

  initRankedListDom(12);
  initCueBarsDom();

  const controller = new HouseSceneController(el.canvas, el.presetSelect.value);
  controller.hourOfDay = parseFloat(el.sliderHour.value);

  const minimap = new HouseMinimap(el.minimapCanvas, (wx, wz) => {
    controller.setFixedCamera(null);
    controller.walkToPoint(wx, wz);
  });

  controller.onRoomChange = () => {
    refreshDeviceButtons(controller);
    syncProximityUi(controller);
    scheduleContextSync(controller);
    minimap.drawIfNeeded(controller, performance.now(), true);
  };
  controller.onProximityChange = () => {
    syncProximityUi(controller);
    minimap.drawIfNeeded(controller, performance.now(), true);
  };
  controller.onDeviceSelect = (dev) => {
    syncProximityUi(controller);
    minimap.drawIfNeeded(controller, performance.now(), true);
    if (currentMode === 'free_play') {
      scheduleContextSync(controller, { selected_device: dev.id });
    }
  };
  controller.onDeviceClose = () => {
    syncProximityUi(controller);
    minimap.drawIfNeeded(controller, performance.now(), true);
  };
  controller.onDeviceTooFar = (dev, dist) => {
    setHidden(el.proximityPrompt, false);
    setText(el.proximityText, `Move closer (< 2.8 m) to use ${dev.label} (now ${dist.toFixed(1)} m)`);
  };
  controller.onAutoDisableHigh = (fpsVal, disabledPreset = 'High') => {
    el.presetSelect.value = 'Balanced';
    setText(el.presetWarning, `${disabledPreset} preset auto-disabled (${fpsVal.toFixed(1)} fps < 35 fps); switched to Balanced.`);
    setHidden(el.presetWarning, false);
  };

  let lastPerfDomMs = -Infinity;
  controller.onPostRender = (now) => {
    const isPresentation = document.body.classList.contains('presentation-mode');
    if (!isPresentation) {
      if (!el.controlPanel.classList.contains('collapsed')) {
        minimap.drawIfNeeded(controller, now, false);
      }
      if (now - lastPerfDomMs >= 250) {
        lastPerfDomMs = now;
        updatePerfOverlayDom(controller);
      }
    }
  };

  window.__DEMO_CTRL__ = controller;

  let assetStatus = null;
  try {
    const aRes = await fetch('/api/assets_status');
    if (aRes.ok) {
      assetStatus = await aRes.json();
      if (!assetStatus.ready) {
        showMissingAssetsHelp(assetStatus);
        return;
      }
    }
  } catch {
    // Allow standalone preview to try loading directly and catch below if missing
  }

  try {
    await controller.init((msg) => {
      setText(el.loadingStatus, msg);
    });
  } catch (err) {
    showMissingAssetsHelp(assetStatus, err?.message || String(err));
    return;
  }

  setHidden(el.loadingOverlay, true);
  refreshDeviceButtons(controller);
  syncProximityUi(controller);
  minimap.drawIfNeeded(controller, performance.now(), true);
  updatePerfOverlayDom(controller);

  try {
    const res = await fetch('/api/state');
    if (res.ok) applyBackendStateImmediate(await res.json(), controller, { isInitial: true, fromPatch: false });
  } catch {
    // Allow standalone visual mode
  }
  scheduleContextSync(controller);

  el.chkUnlockHigh.addEventListener('change', () => {
    const unlocked = el.chkUnlockHigh.checked;
    if (el.optQualityPreset) {
      el.optQualityPreset.hidden = !unlocked;
      el.optQualityPreset.disabled = !unlocked;
    }
    el.optHighPreset.hidden = !unlocked;
    el.optHighPreset.disabled = !unlocked;
    if (!unlocked && (el.presetSelect.value === 'High' || el.presetSelect.value === 'Quality')) {
      el.presetSelect.value = 'Balanced';
      controller.setPreset('Balanced');
    }
  });

  el.presetSelect.addEventListener('change', () => {
    setHidden(el.presetWarning, true);
    controller.setPreset(el.presetSelect.value);
    controller.resetPerfSamples();
  });

  const resetSessionFromUi = async () => {
    const nextMode = el.modeSelect.value;
    let nextStrategy = el.strategySelect ? el.strategySelect.value : 'learned_multi_cue';
    if (nextMode === 'free_play' && nextStrategy === 'oracle') nextStrategy = 'learned_multi_cue';
    const nextScenario = el.scenarioSelect ? el.scenarioSelect.value : 'stationary_heterogeneous';
    const seedVal = Math.max(1, parseInt(el.inputSeed?.value || '42', 10) || 42);
    const acc = parseFloat(el.sliderAccuracy.value) / 100.0;
    const info = controller.getActiveRoomInfo();
    try {
      const res = await fetch('/api/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode: nextMode,
          strategy: nextStrategy,
          scenario: nextScenario,
          accuracy: acc,
          seed: seedVal,
          room: info.backendRoomKey,
          hour_of_day: parseFloat(el.sliderHour.value),
          temp_c: parseFloat(el.sliderTemp.value),
          light_pct: parseFloat(el.sliderLight.value),
        }),
      });
      if (res.ok) applyBackendStateImmediate(await res.json(), controller, { isInitial: true, fromPatch: false });
    } catch {
      // ignore offline
    }
  };

  el.modeSelect.addEventListener('change', resetSessionFromUi);
  if (el.strategySelect) el.strategySelect.addEventListener('change', resetSessionFromUi);
  if (el.scenarioSelect) el.scenarioSelect.addEventListener('change', resetSessionFromUi);
  if (el.btnResetSession) el.btnResetSession.addEventListener('click', resetSessionFromUi);

  if (el.btnExportCsv) {
    el.btnExportCsv.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/export_csv');
        if (!res.ok) return;
        const text = await res.text();
        const blob = new Blob([text], { type: 'text/csv;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `demo_session_seed${currentState?.seed ?? 42}_${currentMode}.csv`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      } catch {
        // ignore offline
      }
    });
  }

  const runComparisonFromModal = async () => {
    const scen = el.cmpScenario?.value || 'stationary_heterogeneous';
    const seedVal = Math.max(1, parseInt(el.cmpSeed?.value || '42', 10) || 42);
    const nEp = Math.max(5, Math.min(100, parseInt(el.cmpEpisodes?.value || '30', 10) || 30));
    setText(el.cmpStatus, `Running 5 strategies via batch evaluator on ${scen} (${nEp} episodes, seed=${seedVal})…`);
    try {
      const res = await fetch('/api/run_comparison', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scenario: scen,
          seed: seedVal,
          n_episodes: nEp,
        }),
      });
      if (!res.ok) {
        setText(el.cmpStatus, 'Comparison failed.');
        return;
      }
      const data = await res.json();
      setText(el.cmpDemoLabel, data.label || 'demo runs, not paper results');
      setText(
        el.cmpStatus,
        `${data.label} | scenario=${data.scenario} | seed=${data.seed} | episodes=${data.n_episodes} | accuracy=${(data.decoder_accuracy * 100).toFixed(1)}%`,
      );
      if (el.cmpTableBody && Array.isArray(data.strategies)) {
        el.cmpTableBody.innerHTML = '';
        for (const row of data.strategies) {
          const tr = document.createElement('tr');
          if (row.strategy === 'learned_multi_cue') tr.className = 'is-learned';
          const cells = [
            STRATEGY_LABELS[row.strategy] || row.strategy,
            row.mean_presses_capped.toFixed(2),
            row.mean_wrong_executions.toFixed(2),
            `${(row.completion_rate * 100).toFixed(1)}%`,
            (row.mean_target_rank + 1).toFixed(2),
          ];
          for (const val of cells) {
            const td = document.createElement('td');
            td.textContent = val;
            tr.appendChild(td);
          }
          el.cmpTableBody.appendChild(tr);
        }
      }
    } catch {
      setText(el.cmpStatus, 'Backend unreachable.');
    }
  };

  if (el.btnOpenComparison && el.comparisonModal) {
    el.btnOpenComparison.addEventListener('click', () => {
      if (el.cmpScenario && el.scenarioSelect) el.cmpScenario.value = el.scenarioSelect.value;
      if (el.cmpSeed && el.inputSeed) el.cmpSeed.value = el.inputSeed.value;
      setHidden(el.comparisonModal, false);
    });
  }
  if (el.btnCloseComparison && el.comparisonModal) {
    el.btnCloseComparison.addEventListener('click', () => setHidden(el.comparisonModal, true));
  }
  if (el.btnRunComparison) {
    el.btnRunComparison.addEventListener('click', runComparisonFromModal);
  }

  el.btnCollapseHud.addEventListener('click', () => {
    const next = !el.controlPanel.classList.contains('collapsed');
    setHudCollapsed(next);
    if (!next) minimap.drawIfNeeded(controller, performance.now(), true);
  });
  el.btnPresentation.addEventListener('click', () => {
    setPresentationMode(!document.body.classList.contains('presentation-mode'));
  });
  el.btnExitPresentation.addEventListener('click', () => setPresentationMode(false));

  el.btnOpenNearby.addEventListener('click', () => controller.selectNearbyDevice());
  el.btnCloseMi.addEventListener('click', () => controller.clearSelectedDevice());

  for (const btn of el.miBtns) {
    btn.addEventListener('click', () => sendMiPress(btn.dataset.action, controller));
  }

  el.btnNextEpisode.addEventListener('click', async () => {
    try {
      const res = await fetch('/api/next_episode', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      if (res.ok) scheduleBackendStateApply(await res.json(), controller, { isInitial: false, fromPatch: false });
    } catch {
      // ignore
    }
  });

  window.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT')) return;
    if (e.code === 'KeyH') setHudCollapsed(!el.controlPanel.classList.contains('collapsed'));
    else if (e.code === 'KeyP') setPresentationMode(!document.body.classList.contains('presentation-mode'));
    else if (e.code === 'KeyE') controller.selectNearbyDevice();
    else if (controller.selectedDevice) {
      if (e.code === 'Digit1') sendMiPress('left_fist', controller);
      else if (e.code === 'Digit2') sendMiPress('right_fist', controller);
      else if (e.code === 'Digit3') sendMiPress('both_feet', controller);
      else if (e.code === 'Digit4') sendMiPress('both_fists', controller);
    }
  });

  el.sliderHour.addEventListener('input', () => scheduleContextSync(controller));
  el.sliderTemp.addEventListener('input', () => scheduleContextSync(controller));
  el.sliderLight.addEventListener('input', () => scheduleContextSync(controller));
  el.sliderAccuracy.addEventListener('input', () => scheduleContextSync(controller));

  el.btnLamp.addEventListener('click', () => {
    controller.setLampOn(!controller.lampOn);
    refreshDeviceButtons(controller);
    if (currentMode === 'free_play') scheduleContextSync(controller, {}, true);
  });
  el.btnFan.addEventListener('click', () => {
    controller.setFanOn(!controller.fanOn);
    refreshDeviceButtons(controller);
    if (currentMode === 'free_play') scheduleContextSync(controller, {}, true);
  });
  el.btnTv.addEventListener('click', () => {
    controller.setTvOn(!controller.tvOn);
    refreshDeviceButtons(controller);
    if (currentMode === 'free_play') scheduleContextSync(controller, {}, true);
  });
  el.btnAc.addEventListener('click', () => {
    controller.setAcOn(!controller.acOn);
    refreshDeviceButtons(controller);
    if (currentMode === 'free_play') scheduleContextSync(controller, {}, true);
  });
  el.btnCurtains.addEventListener('click', () => {
    controller.setCurtainsOpen(controller.curtainsOpen > 0.5 ? 0.0 : 1.0);
    refreshDeviceButtons(controller);
    if (currentMode === 'free_play') scheduleContextSync(controller, {}, true);
  });
  el.btnLock.addEventListener('click', () => {
    controller.setDoorLocked(!controller.doorLocked);
    refreshDeviceButtons(controller);
    if (currentMode === 'free_play') scheduleContextSync(controller, {}, true);
  });

  el.btnDay.addEventListener('click', () => {
    el.sliderHour.value = '10.0';
    el.sliderLight.value = '85';
    for (const rk of ['bedroom_1', 'living_room', 'kitchen', 'hallway', 'bathroom', 'bedroom_2']) {
      controller.setRoomLampOn(rk, false);
      if (controller.deviceState[rk]?.curtainsOpen !== undefined) {
        controller.deviceState[rk].curtainsOpen = 0.85;
      }
    }
    controller.setDoorLocked(false);
    refreshDeviceButtons(controller);
    scheduleContextSync(controller, {}, true);
  });
  el.btnNight.addEventListener('click', () => {
    el.sliderHour.value = '22.5';
    el.sliderLight.value = '20';
    for (const rk of ['bedroom_1', 'living_room', 'kitchen', 'hallway', 'bathroom', 'bedroom_2']) {
      controller.setRoomLampLevel(rk, 0.9);
      if (controller.deviceState[rk]?.curtainsOpen !== undefined) {
        controller.deviceState[rk].curtainsOpen = 0.1;
      }
    }
    controller.setDoorLocked(true);
    refreshDeviceButtons(controller);
    scheduleContextSync(controller, {}, true);
  });

  window.__DEMO_CTRL__ = controller;
}

bootstrap();
