import test from 'node:test';
import assert from 'node:assert/strict';
import {
  HOUSE_ROOM_KEYS,
  applyBackendVisualsToHouse,
  createHouseDeviceState,
  createRoomDeviceState,
  stepRoomDeviceState,
} from '../src/deviceAnimator.js';

const DT = 1 / 60;

function advanceFrames(ds, nFrames, dt = DT) {
  const trace = [
    {
      lampCurrent: ds.lampCurrent,
      fanVel: ds.fanVel,
      fanAngle: ds.fanAngle,
      acAngle: ds.acAngle,
      curtainCurrent: ds.curtainCurrent,
      tvCurrent: ds.tvCurrent,
      lockCurrent: ds.lockCurrent,
    },
  ];
  for (let i = 0; i < nFrames; i += 1) {
    stepRoomDeviceState(ds, dt);
    trace.push({
      lampCurrent: ds.lampCurrent,
      fanVel: ds.fanVel,
      fanAngle: ds.fanAngle,
      acAngle: ds.acAngle,
      curtainCurrent: ds.curtainCurrent,
      tvCurrent: ds.tvCurrent,
      lockCurrent: ds.lockCurrent,
    });
  }
  return trace;
}

test('lamp fade reversing mid-animation continues monotonically from current pose with no jumps', () => {
  const ds = createRoomDeviceState('bedroom_1', { lampLevel: 0.0 });
  ds.lampLevel = 1.0;
  advanceFrames(ds, 7); // ~117 ms into 0->1 fade
  const midPose = ds.lampCurrent;
  assert.ok(midPose > 0.3 && midPose < 0.9, `expected mid fade pose, got ${midPose}`);

  // Interrupt and reverse target back to 0.0 (e.g. Lights Off or Undo)
  ds.lampLevel = 0.0;
  const trace = advanceFrames(ds, 40);
  // First step must start strictly from midPose without jumping
  assert.ok(Math.abs(trace[1].lampCurrent - midPose) < 0.2);
  assert.ok(trace[1].lampCurrent < midPose);
  for (let i = 1; i < trace.length; i += 1) {
    assert.ok(trace[i].lampCurrent <= trace[i - 1].lampCurrent + 1e-12);
    assert.ok(Math.abs(trace[i].lampCurrent - trace[i - 1].lampCurrent) < 0.2);
  }
  assert.ok(ds.lampCurrent < 0.02);
});

test('ceiling fan inertia reversing spin-up -> spin-down -> spin-up stays C1 continuous', () => {
  const ds = createRoomDeviceState('bedroom_1', { fanOn: false });
  ds.fanOn = true;
  advanceFrames(ds, 25); // ~0.42 s spin-up
  const velAtOff = ds.fanVel;
  const angleAtOff = ds.fanAngle;
  assert.ok(velAtOff > 3.0 && velAtOff < 9.5, `expected mid spin-up velocity, got ${velAtOff}`);

  // Reverse off mid-spin-up: coasts down from velAtOff, angle continues advancing cleanly
  ds.fanOn = false;
  const downTrace = advanceFrames(ds, 18);
  assert.ok(downTrace[1].fanVel < velAtOff);
  assert.ok(Math.abs(downTrace[1].fanVel - velAtOff) < 0.4);
  assert.ok(downTrace[1].fanAngle > angleAtOff);
  for (let i = 1; i < downTrace.length; i += 1) {
    assert.ok(downTrace[i].fanVel < downTrace[i - 1].fanVel);
    assert.ok(downTrace[i].fanAngle >= downTrace[i - 1].fanAngle);
  }

  // Re-engage fan mid-coast before it reaches zero
  const velAtOnAgain = ds.fanVel;
  assert.ok(velAtOnAgain > 1.0 && velAtOnAgain < velAtOff);
  ds.fanOn = true;
  const upTrace = advanceFrames(ds, 20);
  assert.ok(Math.abs(upTrace[1].fanVel - velAtOnAgain) < 0.4);
  for (let i = 1; i < upTrace.length; i += 1) {
    assert.ok(upTrace[i].fanVel > upTrace[i - 1].fanVel);
  }
});

test('curtains, AC louvres, TV, and door lock continue smoothly when reversed mid-motion', () => {
  const living = createRoomDeviceState('living_room', { curtainsOpen: 1.0, tvOn: false, acOn: false });
  living.curtainsOpen = 0.0;
  living.tvOn = true;
  living.acOn = true;
  advanceFrames(living, 12);

  const curMid = living.curtainCurrent;
  const tvMid = living.tvCurrent;
  const acMid = living.acAngle;
  assert.ok(curMid > 0.25 && curMid < 0.85, `curtain mid=${curMid}`);
  assert.ok(tvMid > 0.5 && tvMid < 1.55, `tv mid=${tvMid}`);
  assert.ok(acMid < -0.05, `ac mid=${acMid}`);

  // Reverse curtains to 0.7 (Comfort), TV off, AC off mid-animation
  living.curtainsOpen = 0.7;
  living.tvOn = false;
  living.acOn = false;
  const revTrace = advanceFrames(living, 35);
  assert.ok(Math.abs(revTrace[1].curtainCurrent - curMid) < 0.08);
  assert.ok(Math.abs(revTrace[1].tvCurrent - tvMid) < 0.25);
  assert.ok(Math.abs(revTrace[1].acAngle - acMid) < 0.08);
  for (let i = 1; i < revTrace.length; i += 1) {
    assert.ok(revTrace[i].curtainCurrent >= revTrace[i - 1].curtainCurrent);
    assert.ok(revTrace[i].tvCurrent <= revTrace[i - 1].tvCurrent);
  }

  // Door lock mid-transition reversal
  const hall = createRoomDeviceState('hallway', { doorLocked: false });
  hall.doorLocked = true;
  advanceFrames(hall, 6);
  const lockMid = hall.lockCurrent;
  assert.ok(lockMid > 0.3 && lockMid < 0.9);
  hall.doorLocked = false;
  const lockTrace = advanceFrames(hall, 20);
  assert.ok(Math.abs(lockTrace[1].lockCurrent - lockMid) < 0.16);
  for (let i = 1; i < lockTrace.length; i += 1) {
    assert.ok(lockTrace[i].lockCurrent <= lockTrace[i - 1].lockCurrent);
  }
});

test('backend wrong command, undo, dim/comfort levels, and macros reflect across rooms', () => {
  const house = createHouseDeviceState(10.0); // daytime initial: lamps 0.0, curtains 0.85, doorLocked false
  const undoSlot = { snapshot: null };

  // 1. Complete Dim Lights -> distinct intermediate level 0.3 (not boolean 1.0)
  applyBackendVisualsToHouse(
    house,
    undoSlot,
    { lamp_level: 0.3, fan_on: false, ac_on: false, curtains_open: 0.85, tv_on: false, door_locked: false },
    'bedroom_1',
    { executed_command: 'Dim Lights', undo_event: null },
  );
  assert.equal(house.bedroom_1.lampLevel, 0.3);
  assert.equal(house.living_room.lampLevel, 0.0);

  // 2. Wrongly execute AC/Fan On -> wrong devices (fan & AC) turn on in active room
  applyBackendVisualsToHouse(
    house,
    undoSlot,
    { lamp_level: 0.3, fan_on: true, ac_on: true, curtains_open: 0.85, tv_on: false, door_locked: false },
    'bedroom_1',
    { executed_command: 'AC/Fan On', undo_event: 'wrong_executed' },
  );
  assert.equal(house.bedroom_1.fanOn, true);
  assert.equal(house.bedroom_1.acOn, true);

  // Advance 10 frames so fan/AC have non-zero mid-motion velocity/angle before Undo!
  advanceFrames(house.bedroom_1, 10);
  const preUndoFanVel = house.bedroom_1.fanVel;
  assert.ok(preUndoFanVel > 1.0);

  // 3. Undo reverses wrong device targets while keeping in-flight pose continuous
  applyBackendVisualsToHouse(
    house,
    undoSlot,
    { lamp_level: 0.3, fan_on: false, ac_on: false, curtains_open: 0.85, tv_on: false, door_locked: false },
    'bedroom_1',
    { executed_command: null, undo_event: 'undone' },
  );
  assert.equal(house.bedroom_1.fanOn, false);
  assert.equal(house.bedroom_1.acOn, false);
  assert.equal(house.bedroom_1.fanVel, preUndoFanVel);

  // 4. Macro wrong execution (Sleep) alters multiple rooms & devices; Undo restores all 6 zones
  applyBackendVisualsToHouse(
    house,
    undoSlot,
    { lamp_level: 0.65, fan_on: false, ac_on: true, curtains_open: 0.7, tv_on: true, door_locked: false },
    'bedroom_1',
    { executed_command: 'Comfort', undo_event: null },
  );
  for (const rk of HOUSE_ROOM_KEYS) {
    assert.equal(house[rk].lampLevel, 0.65);
    assert.equal(house[rk].acOn, true);
  }
  assert.equal(house.living_room.tvOn, true);
  assert.equal(house.hallway.doorLocked, false);

  // Wrongly execute Sleep -> turns lamps off, closes curtains, locks door, stops TV
  applyBackendVisualsToHouse(
    house,
    undoSlot,
    { lamp_level: 0.0, fan_on: false, ac_on: true, curtains_open: 0.0, tv_on: false, door_locked: true },
    'bedroom_1',
    { executed_command: 'Sleep', undo_event: 'wrong_executed' },
  );
  for (const rk of HOUSE_ROOM_KEYS) {
    assert.equal(house[rk].lampLevel, 0.0);
    if (house[rk].curtainsOpen !== undefined) assert.equal(house[rk].curtainsOpen, 0.0);
  }
  assert.equal(house.living_room.tvOn, false);
  assert.equal(house.hallway.doorLocked, true);

  // Undo reverts Sleep back to Comfort across every room cleanly
  applyBackendVisualsToHouse(
    house,
    undoSlot,
    { lamp_level: 0.65, fan_on: false, ac_on: true, curtains_open: 0.7, tv_on: true, door_locked: false },
    'bedroom_1',
    { executed_command: null, undo_event: 'undone' },
  );
  for (const rk of HOUSE_ROOM_KEYS) {
    assert.equal(house[rk].lampLevel, 0.65);
    if (house[rk].curtainsOpen !== undefined) assert.equal(house[rk].curtainsOpen, 0.7);
  }
  assert.equal(house.living_room.tvOn, true);
  assert.equal(house.hallway.doorLocked, false);
});
