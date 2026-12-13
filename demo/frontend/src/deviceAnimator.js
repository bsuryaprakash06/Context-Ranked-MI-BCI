/**
 * Pure, allocation-free device animation steppers and backend-to-3D visual state mapper.
 * Zero DOM/Three.js dependencies so fake-clock unit tests run deterministically in Node.
 */

export const HOUSE_ROOM_KEYS = [
  'bedroom_1',
  'living_room',
  'kitchen',
  'hallway',
  'bathroom',
  'bedroom_2',
];

export const CURTAIN_ROOM_KEYS = new Set(['bedroom_1', 'living_room', 'kitchen', 'bedroom_2']);
export const MACRO_COMMAND_NAMES = new Set(['Comfort', 'Sleep', 'Away']);

function clamp01(val) {
  return Math.max(0.0, Math.min(1.0, Number(val)));
}

/**
 * Create initial animated pose + target state for one room's devices.
 */
export function createRoomDeviceState(roomKey, opts = {}) {
  const lampLevel = clamp01(opts.lampLevel ?? 0.9);
  const curtainsOpen = clamp01(opts.curtainsOpen ?? 0.1);
  const fanOn = Boolean(opts.fanOn ?? false);
  const acOn = Boolean(opts.acOn ?? false);
  const state = {
    lampLevel,
    lampCurrent: lampLevel,
    fanOn,
    fanVel: fanOn ? 10.5 : 0.0,
    fanAngle: 0.0,
    acOn,
    acPhase: 0.0,
    acAngle: acOn ? -0.38 : 0.0,
    acLedCurrent: acOn ? 2.2 : 0.25,
  };
  if (CURTAIN_ROOM_KEYS.has(roomKey)) {
    state.curtainsOpen = curtainsOpen;
    state.curtainCurrent = curtainsOpen;
  }
  if (roomKey === 'living_room') {
    const tvOn = Boolean(opts.tvOn ?? false);
    state.tvOn = tvOn;
    state.tvCurrent = tvOn ? 1.65 : 0.0;
  }
  if (roomKey === 'hallway') {
    const doorLocked = Boolean(opts.doorLocked ?? true);
    state.doorLocked = doorLocked;
    state.lockCurrent = doorLocked ? 1.0 : 0.0;
  }
  return state;
}

/**
 * Create initial target+pose dictionary for all 6 zones.
 */
export function createHouseDeviceState(hourOfDay = 22.5) {
  const isDay = hourOfDay >= 6.0 && hourOfDay < 19.0;
  const defaults = {
    lampLevel: isDay ? 0.0 : 0.9,
    curtainsOpen: isDay ? 0.85 : 0.1,
    fanOn: false,
    acOn: false,
    tvOn: false,
    doorLocked: !isDay,
  };
  const house = {};
  for (const rk of HOUSE_ROOM_KEYS) {
    house[rk] = createRoomDeviceState(rk, defaults);
  }
  return house;
}

/**
 * Advance one room's animated device pose smoothly over dt seconds from its current pose.
 * Reversing any target mid-animation continues smoothly without snaps or jumps.
 */
export function stepRoomDeviceState(ds, dtSeconds) {
  if (!ds) return;
  const dt = Math.min(0.05, Math.max(0.0, Number(dtSeconds) || 0.0));
  if (dt <= 0.0) return;

  // Lamp: 200-300 ms smooth fade toward target brightness [0..1]
  const kLamp = 1.0 - Math.exp(-12.0 * dt);
  ds.lampCurrent += (ds.lampLevel - ds.lampCurrent) * kLamp;

  // Ceiling fan: inertial acceleration/deceleration and continuous phase integration
  const targetVel = ds.fanOn ? 10.5 : 0.0;
  const kFan = 1.0 - Math.exp(-2.2 * dt);
  ds.fanVel += (targetVel - ds.fanVel) * kFan;
  ds.fanAngle += ds.fanVel * dt;

  // AC louvre & status LED
  const kAc = 1.0 - Math.exp(-6.0 * dt);
  let targetAc = 0.0;
  if (ds.acOn) {
    ds.acPhase += dt * 1.8;
    targetAc = -0.38 + Math.sin(ds.acPhase) * 0.20;
  }
  ds.acAngle += (targetAc - ds.acAngle) * kAc;

  const targetLed = ds.acOn ? 2.2 : 0.25;
  ds.acLedCurrent += (targetLed - ds.acLedCurrent) * (1.0 - Math.exp(-8.0 * dt));

  // Living Room TV emissive
  if (ds.tvCurrent !== undefined) {
    const targetTv = ds.tvOn ? 1.65 : 0.0;
    ds.tvCurrent += (targetTv - ds.tvCurrent) * (1.0 - Math.exp(-9.0 * dt));
  }

  // Hallway smart deadbolt
  if (ds.lockCurrent !== undefined) {
    const targetLock = ds.doorLocked ? 1.0 : 0.0;
    ds.lockCurrent += (targetLock - ds.lockCurrent) * (1.0 - Math.exp(-10.0 * dt));
  }

  // Window curtains
  if (ds.curtainCurrent !== undefined) {
    const kCurtain = 1.0 - Math.exp(-4.5 * dt);
    ds.curtainCurrent += (ds.curtainsOpen - ds.curtainCurrent) * kCurtain;
  }
}

/**
 * Snapshot only target (non-pose) device fields across all rooms so Undo preserves current animation poses.
 */
export function snapshotHouseTargets(house) {
  const snap = {};
  for (const rk of HOUSE_ROOM_KEYS) {
    const ds = house[rk];
    if (!ds) continue;
    snap[rk] = {
      lampLevel: ds.lampLevel,
      fanOn: ds.fanOn,
      acOn: ds.acOn,
      curtainsOpen: ds.curtainsOpen,
      tvOn: ds.tvOn,
      doorLocked: ds.doorLocked,
    };
  }
  return snap;
}

/**
 * Restore target device fields across all rooms from a snapshot without resetting in-flight poses.
 */
export function restoreHouseTargets(house, snap) {
  if (!snap) return;
  for (const rk of HOUSE_ROOM_KEYS) {
    const ds = house[rk];
    const src = snap[rk];
    if (!ds || !src) continue;
    if (typeof src.lampLevel === 'number') ds.lampLevel = clamp01(src.lampLevel);
    if (typeof src.fanOn === 'boolean') ds.fanOn = src.fanOn;
    if (typeof src.acOn === 'boolean') ds.acOn = src.acOn;
    if (ds.curtainsOpen !== undefined && typeof src.curtainsOpen === 'number') {
      ds.curtainsOpen = clamp01(src.curtainsOpen);
    }
    if (ds.tvOn !== undefined && typeof src.tvOn === 'boolean') ds.tvOn = src.tvOn;
    if (ds.doorLocked !== undefined && typeof src.doorLocked === 'boolean') ds.doorLocked = src.doorLocked;
  }
}

/**
 * Reconcile backend device_visuals + press/undo event onto per-room targets.
 * - Macros (Comfort, Sleep, Away) and initialSync apply to all rooms.
 * - Single-device commands apply to activeRoomKey (lamp/fan/ac/curtains) or global TV/DoorLock.
 * - Wrong executions snapshot all room targets so Undo reverses every modified device cleanly.
 */
export function applyBackendVisualsToHouse(
  house,
  undoSlot,
  visuals,
  activeRoomKey,
  pressEvent = null,
  isInitialSync = false,
) {
  if (!visuals) return;

  if (pressEvent?.undo_event === 'undone' && undoSlot?.snapshot) {
    restoreHouseTargets(house, undoSlot.snapshot);
    undoSlot.snapshot = null;
  } else if (pressEvent?.undo_event === 'wrong_executed' && undoSlot) {
    undoSlot.snapshot = snapshotHouseTargets(house);
  }

  const execCmd = pressEvent?.executed_command || null;
  const applyHouseWide = Boolean(isInitialSync || (execCmd && MACRO_COMMAND_NAMES.has(execCmd)));
  const targetRooms = applyHouseWide
    ? HOUSE_ROOM_KEYS
    : activeRoomKey && activeRoomKey !== 'bathroom' && house[activeRoomKey]
      ? [activeRoomKey]
      : [];

  for (const rk of targetRooms) {
    const ds = house[rk];
    if (!ds) continue;
    if (typeof visuals.lamp_level === 'number') ds.lampLevel = clamp01(visuals.lamp_level);
    if (typeof visuals.fan_on === 'boolean') ds.fanOn = visuals.fan_on;
    if (typeof visuals.ac_on === 'boolean') ds.acOn = visuals.ac_on;
    if (ds.curtainsOpen !== undefined && typeof visuals.curtains_open === 'number') {
      ds.curtainsOpen = clamp01(visuals.curtains_open);
    }
  }

  if (typeof visuals.tv_on === 'boolean' && house.living_room) {
    house.living_room.tvOn = visuals.tv_on;
  }
  if (typeof visuals.door_locked === 'boolean' && house.hallway) {
    house.hallway.doorLocked = visuals.door_locked;
  }
}
