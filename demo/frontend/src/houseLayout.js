import * as THREE from 'three';

/**
 * Spatial metadata, collision AABBs, BFS doorway waypoint router, portal culling,
 * per-room clickable devices, and fixed inspection cameras for the 6-zone 185.6 m2 home.
 */

export const AVATAR_RADIUS = 0.24;
export const DEVICE_INTERACT_RADIUS = 2.75;
export const DEVICE_CLOSE_RADIUS = 3.15;

export const ROOM_CONFIGS = [
  {
    key: 'bedroom_1',
    backendRoomKey: 'bedroom',
    cueRoom: 'bedroom',
    label: 'Bedroom 1',
    shortLabel: 'Bed 1',
    hasDevices: true,
    bounds: { minX: -2.82, maxX: 2.98, minZ: -2.50, maxZ: 2.50 },
    glbUrl: '/assets/bedroom_1.glb',
    dayLmUrl: '/assets/baked/lm_bedroom_day.png',
    nightLmUrl: '/assets/baked/lm_bedroom_night.png',
    lampLightPos: new THREE.Vector3(-0.98, 0.88, -2.18),
    lampLightDistance: 3.6,
    lampLightIntensity: 2.8,
    fanRotorName: 'Bedroom_Fan_Rotor',
    louvreName: 'Bedroom_AC_Louvre',
  },
  {
    key: 'living_room',
    backendRoomKey: 'living_room',
    cueRoom: 'living_room',
    label: 'Living Room',
    shortLabel: 'Living',
    hasDevices: true,
    bounds: { minX: -9.30, maxX: -2.98, minZ: -3.00, maxZ: 3.00 },
    glbUrl: '/assets/living_room.glb',
    dayLmUrl: '/assets/baked/lm_living_day.png',
    nightLmUrl: '/assets/baked/lm_living_night.png',
    lampLightPos: new THREE.Vector3(-8.50, 1.56, 0.45),
    lampLightDistance: 4.5,
    lampLightIntensity: 3.4,
    fanRotorName: 'Living_Fan_Rotor',
    louvreName: 'Living_AC_Louvre',
  },
  {
    key: 'kitchen',
    backendRoomKey: 'kitchen',
    cueRoom: 'kitchen',
    label: 'Kitchen',
    shortLabel: 'Kitchen',
    hasDevices: true,
    bounds: { minX: -9.30, maxX: -5.00, minZ: -11.50, maxZ: -3.16 },
    glbUrl: '/assets/kitchen.glb',
    dayLmUrl: '/assets/baked/lm_kitchen_day.png',
    nightLmUrl: '/assets/baked/lm_kitchen_night.png',
    lampLightPos: new THREE.Vector3(-6.88, 2.02, -8.15),
    lampLightDistance: 5.0,
    lampLightIntensity: 3.5,
    fanRotorName: 'Kitchen_Fan_Rotor',
    louvreName: 'Kitchen_AC_Louvre',
  },
  {
    key: 'hallway',
    backendRoomKey: 'hallway',
    cueRoom: 'entryway',
    label: 'Hallway (Entry)',
    shortLabel: 'Hallway',
    hasDevices: true,
    bounds: { minX: -4.84, maxX: 5.40, minZ: -5.66, maxZ: -3.16 },
    glbUrl: '/assets/hallway.glb',
    dayLmUrl: '/assets/baked/lm_hallway_day.png',
    nightLmUrl: '/assets/baked/lm_hallway_night.png',
    lampLightPos: new THREE.Vector3(2.30, 2.26, -4.40),
    lampLightDistance: 4.8,
    lampLightIntensity: 3.2,
    fanRotorName: 'Hall_Fan_Rotor',
    louvreName: 'Hall_AC_Louvre',
  },
  {
    key: 'bathroom',
    backendRoomKey: 'bathroom',
    cueRoom: null,
    label: 'Bathroom',
    shortLabel: 'Bath',
    hasDevices: false,
    bounds: { minX: -4.84, maxX: -0.84, minZ: -11.50, maxZ: -5.82 },
    glbUrl: '/assets/bathroom.glb',
    dayLmUrl: '/assets/baked/lm_bathroom_day.png',
    nightLmUrl: '/assets/baked/lm_bathroom_night.png',
    lampLightPos: new THREE.Vector3(-1.18, 1.95, -8.20),
    lampLightDistance: 3.8,
    lampLightIntensity: 2.2,
    fanRotorName: null,
    louvreName: null,
  },
  {
    key: 'bedroom_2',
    backendRoomKey: 'bedroom_2',
    cueRoom: 'bedroom',
    label: 'Bedroom 2',
    shortLabel: 'Bed 2',
    hasDevices: true,
    bounds: { minX: -0.68, maxX: 5.40, minZ: -11.50, maxZ: -5.82 },
    glbUrl: '/assets/bedroom_2.glb',
    dayLmUrl: '/assets/baked/lm_bedroom2_day.png',
    nightLmUrl: '/assets/baked/lm_bedroom2_night.png',
    lampLightPos: new THREE.Vector3(0.92, 0.88, -11.18),
    lampLightDistance: 3.8,
    lampLightIntensity: 2.8,
    fanRotorName: 'Bed2_Fan_Rotor',
    louvreName: 'Bed2_AC_Louvre',
  },
];

export const ROOM_BY_KEY = new Map(ROOM_CONFIGS.map((r) => [r.key, r]));

// Interactable smart devices per physical room (Bathroom intentionally empty: "No devices here")
export const ROOM_DEVICES = {
  bedroom_1: [
    { id: 'lamp', label: 'Bedside Lamp', pos: [-0.98, -2.18], prefixes: ['Bedroom_Lamp'], anchorY: 0.72 },
    { id: 'fan', label: 'Ceiling Fan', pos: [0.05, 0.10], prefixes: ['Bedroom_Fan'], anchorY: 2.62 },
    { id: 'ac', label: 'Bedroom AC', pos: [-1.75, -2.38], prefixes: ['Bedroom_AC'], anchorY: 2.40 },
    { id: 'curtains', label: 'Bedroom Curtains', pos: [2.79, -0.60], prefixes: ['Bedroom_Curtain'], anchorY: 1.50 },
  ],
  living_room: [
    { id: 'lamp', label: 'Floor Lamp', pos: [-8.50, 0.45], prefixes: ['Living_Lamp'], anchorY: 1.40 },
    { id: 'fan', label: 'Living Fan', pos: [-6.80, -0.25], prefixes: ['Living_Fan'], anchorY: 2.62 },
    { id: 'ac', label: 'Living AC', pos: [-8.65, -2.86], prefixes: ['Living_AC'], anchorY: 2.40 },
    { id: 'curtains', label: 'Living Curtains', pos: [-6.80, 2.80], prefixes: ['Living_Curtain'], anchorY: 1.50 },
    { id: 'tv', label: 'Smart TV', pos: [-6.80, -2.91], prefixes: ['Living_TV'], anchorY: 1.24 },
  ],
  kitchen: [
    { id: 'lamp', label: 'Island Pendant', pos: [-6.88, -8.15], prefixes: ['Kitchen_Lamp'], anchorY: 2.08 },
    { id: 'fan', label: 'Kitchen Fan', pos: [-6.80, -5.75], prefixes: ['Kitchen_Fan'], anchorY: 2.62 },
    { id: 'ac', label: 'Kitchen AC', pos: [-5.55, -11.38], prefixes: ['Kitchen_AC'], anchorY: 2.40 },
    { id: 'curtains', label: 'Kitchen Curtains', pos: [-7.05, -11.32], prefixes: ['Kitchen_Curtain'], anchorY: 1.78 },
  ],
  hallway: [
    { id: 'lamp', label: 'Entry Pendant', pos: [2.30, -4.40], prefixes: ['Hall_Lamp'], anchorY: 2.34 },
    { id: 'fan', label: 'Hallway Fan', pos: [-1.10, -4.40], prefixes: ['Hall_Fan'], anchorY: 2.62 },
    { id: 'ac', label: 'Hallway AC', pos: [4.10, -5.52], prefixes: ['Hall_AC'], anchorY: 2.40 },
    { id: 'door_lock', label: 'Smart Door Lock', pos: [5.39, -4.06], prefixes: ['Hall_DoorLock', 'Hall_Entry'], anchorY: 1.15 },
  ],
  bathroom: [],
  bedroom_2: [
    { id: 'lamp', label: 'Bedside Lamp 2', pos: [0.92, -11.18], prefixes: ['Bed2_Lamp'], anchorY: 0.72 },
    { id: 'fan', label: 'Bedroom 2 Fan', pos: [2.35, -8.60], prefixes: ['Bed2_Fan'], anchorY: 2.62 },
    { id: 'ac', label: 'Bedroom 2 AC', pos: [0.15, -11.38], prefixes: ['Bed2_AC'], anchorY: 2.40 },
    { id: 'curtains', label: 'Bedroom 2 Curtains', pos: [5.20, -8.95], prefixes: ['Bedroom2_Curtain'], anchorY: 1.50 },
  ],
};

export const WALKABLE_ZONES = [
  { name: 'bedroom_1', minX: -2.56, maxX: 2.70, minZ: -2.22, maxZ: 2.22 },
  { name: 'door_bed1_liv', minX: -3.26, maxX: -2.54, minZ: -1.11, maxZ: -0.59 },
  { name: 'living_room', minX: -9.04, maxX: -3.24, minZ: -2.72, maxZ: 2.72 },
  { name: 'door_liv_hall', minX: -4.46, maxX: -3.49, minZ: -3.46, maxZ: -2.70 },
  { name: 'hallway', minX: -4.58, maxX: 5.14, minZ: -5.40, maxZ: -3.42 },
  { name: 'door_hall_kit', minX: -5.28, maxX: -4.56, minZ: -4.71, maxZ: -3.89 },
  { name: 'kitchen', minX: -9.04, maxX: -5.26, minZ: -11.24, maxZ: -3.42 },
  { name: 'door_hall_bath', minX: -3.11, maxX: -2.59, minZ: -6.10, maxZ: -5.38 },
  { name: 'bathroom', minX: -4.58, maxX: -1.10, minZ: -11.24, maxZ: -6.08 },
  { name: 'door_hall_bed2', minX: 0.84, maxX: 1.36, minZ: -6.10, maxZ: -5.38 },
  { name: 'bedroom_2', minX: -0.42, maxX: 5.14, minZ: -11.24, maxZ: -6.08 },
];

export const MINIMAP_DOORWAYS = [
  { minX: -3.02, minZ: -1.35, maxX: -2.78, maxZ: -0.35 },
  { minX: -4.70, minZ: -3.20, maxX: -3.25, maxZ: -2.96 },
  { minX: -5.04, minZ: -4.95, maxX: -4.80, maxZ: -3.65 },
  { minX: -3.35, minZ: -5.86, maxX: -2.35, maxZ: -5.62 },
  { minX: 0.60, minZ: -5.86, maxX: 1.60, maxZ: -5.62 },
];

export const ROOM_ADJACENCY = {
  bedroom_1: ['bedroom_1', 'living_room'],
  living_room: ['living_room', 'bedroom_1', 'hallway'],
  hallway: ['hallway', 'living_room', 'kitchen', 'bathroom', 'bedroom_2'],
  kitchen: ['kitchen', 'hallway'],
  bathroom: ['bathroom', 'hallway'],
  bedroom_2: ['bedroom_2', 'hallway'],
};

function _box(minX, minZ, maxX, maxZ) {
  return new THREE.Box3(new THREE.Vector3(minX, -0.1, minZ), new THREE.Vector3(maxX, 2.6, maxZ));
}

export const PORTAL_BOXES = {
  'bedroom_1->living_room': _box(-3.08, -1.35, -2.72, -0.35),
  'living_room->bedroom_1': _box(-3.08, -1.35, -2.72, -0.35),
  'living_room->hallway': _box(-4.70, -3.22, -3.25, -2.94),
  'hallway->living_room': _box(-4.70, -3.22, -3.25, -2.94),
  'hallway->kitchen': _box(-5.10, -4.95, -4.74, -3.65),
  'kitchen->hallway': _box(-5.10, -4.95, -4.74, -3.65),
  'hallway->bathroom': _box(-3.35, -5.92, -2.35, -5.56),
  'bathroom->hallway': _box(-3.35, -5.92, -2.35, -5.56),
  'hallway->bedroom_2': _box(0.60, -5.92, 1.60, -5.56),
  'bedroom_2->hallway': _box(0.60, -5.92, 1.60, -5.56),
};

export const DOOR_GRAPH = {
  bedroom_1: [{ to: 'living_room', wp: new THREE.Vector3(-2.90, 0.0, -0.85) }],
  living_room: [
    { to: 'bedroom_1', wp: new THREE.Vector3(-2.90, 0.0, -0.85) },
    { to: 'hallway', wp: new THREE.Vector3(-3.98, 0.0, -3.08) },
  ],
  hallway: [
    { to: 'living_room', wp: new THREE.Vector3(-3.98, 0.0, -3.08) },
    { to: 'kitchen', wp: new THREE.Vector3(-4.92, 0.0, -4.30) },
    { to: 'bathroom', wp: new THREE.Vector3(-2.85, 0.0, -5.74) },
    { to: 'bedroom_2', wp: new THREE.Vector3(1.10, 0.0, -5.74) },
  ],
  kitchen: [{ to: 'hallway', wp: new THREE.Vector3(-4.92, 0.0, -4.30) }],
  bathroom: [{ to: 'hallway', wp: new THREE.Vector3(-2.85, 0.0, -5.74) }],
  bedroom_2: [{ to: 'hallway', wp: new THREE.Vector3(1.10, 0.0, -5.74) }],
};

export const OBSTACLE_BOXES = [
  // Bedroom 1
  { minX: -0.66, maxX: 1.16, minZ: -2.50, maxZ: -0.38 },
  { minX: -1.22, maxX: -0.74, minZ: -2.41, maxZ: -1.95 },
  { minX: 1.24, maxX: 1.72, minZ: -2.41, maxZ: -1.95 },
  { minX: -2.77, maxX: -1.47, minZ: 1.75, maxZ: 2.37 },
  { minX: 0.97, maxX: 2.33, minZ: 1.79, maxZ: 2.41 },
  { minX: 1.41, maxX: 1.89, minZ: 1.25, maxZ: 1.71 },
  { minX: -2.90, maxX: -1.94, minZ: -1.65, maxZ: -1.34 },
  // Living Room
  { minX: -7.97, maxX: -5.63, minZ: 0.09, maxZ: 1.04 },
  { minX: -7.47, maxX: -6.13, minZ: -1.09, maxZ: -0.35 },
  { minX: -7.92, maxX: -5.68, minZ: -2.92, maxZ: -2.40 },
  { minX: -8.72, maxX: -8.28, minZ: 0.22, maxZ: 0.68 },
  { minX: -5.18, maxX: -3.02, minZ: 0.87, maxZ: 2.63 },
  // Kitchen (Island shifted Y=8.15 -> Z in [-9.35, -6.95])
  { minX: -9.32, maxX: -8.38, minZ: -11.52, maxZ: -5.35 },
  { minX: -9.32, maxX: -4.98, minZ: -11.52, maxZ: -10.78 },
  { minX: -7.46, maxX: -5.78, minZ: -9.35, maxZ: -6.95 },
  // Hallway
  { minX: 1.60, maxX: 3.00, minZ: -3.67, maxZ: -3.16 },
  { minX: -1.52, maxX: -0.18, minZ: -5.60, maxZ: -5.12 },
  // Bathroom
  { minX: -4.86, maxX: -3.38, minZ: -7.92, maxZ: -6.48 },
  { minX: -4.67, maxX: -3.68, minZ: -11.02, maxZ: -9.18 },
  { minX: -1.54, maxX: -0.82, minZ: -9.07, maxZ: -7.33 },
  { minX: -1.62, maxX: -0.82, minZ: -10.77, maxZ: -10.23 },
  { minX: -2.42, maxX: -2.02, minZ: -6.76, maxZ: -5.76 },
  // Bedroom 2
  { minX: 1.22, maxX: 3.08, minZ: -11.50, maxZ: -9.34 },
  { minX: 0.66, maxX: 1.18, minZ: -11.43, maxZ: -10.93 },
  { minX: 3.12, maxX: 3.64, minZ: -11.43, maxZ: -10.93 },
  { minX: -0.68, maxX: 0.02, minZ: -9.95, maxZ: -8.25 },
  { minX: 3.85, maxX: 5.25, minZ: -7.30, maxZ: -6.05 },
  { minX: 0.34, maxX: 0.66, minZ: -6.76, maxZ: -5.76 },
];

export const FIXED_CAMERAS = {
  overview: {
    room: 'bedroom_1',
    fov: 60,
    pos: new THREE.Vector3(-2.42, 1.86, 1.50),
    target: new THREE.Vector3(0.45, 1.22, -0.95),
    avatarPos: new THREE.Vector3(-1.15, 0.0, 0.25),
    avatarYaw: Math.PI * 0.68,
  },
  bedroom_overview: {
    room: 'bedroom_1',
    fov: 60,
    pos: new THREE.Vector3(-2.42, 1.86, 1.50),
    target: new THREE.Vector3(0.45, 1.22, -0.95),
    avatarPos: new THREE.Vector3(-1.15, 0.0, 0.25),
    avatarYaw: Math.PI * 0.68,
  },
  living_overview: {
    room: 'living_room',
    fov: 67,
    pos: new THREE.Vector3(-3.12, 1.94, 0.22),
    target: new THREE.Vector3(-7.95, 1.18, -0.66),
    avatarPos: new THREE.Vector3(-5.75, 0.0, -0.95),
    avatarYaw: Math.PI * 0.78,
  },
  kitchen_overview: {
    room: 'kitchen',
    fov: 64,
    pos: new THREE.Vector3(-5.20, 1.90, -3.45),
    target: new THREE.Vector3(-7.35, 1.24, -8.50),
    avatarPos: new THREE.Vector3(-7.75, 0.0, -4.55),
    avatarYaw: Math.PI * 0.85,
  },
  hallway_overview: {
    room: 'hallway',
    fov: 60,
    pos: new THREE.Vector3(-3.45, 1.86, -4.40),
    target: new THREE.Vector3(3.30, 1.24, -4.40),
    avatarPos: new THREE.Vector3(0.45, 0.0, -4.40),
    avatarYaw: Math.PI * 0.5,
  },
  bathroom_overview: {
    room: 'bathroom',
    fov: 60,
    pos: new THREE.Vector3(-1.35, 1.86, -6.72),
    target: new THREE.Vector3(-3.55, 1.15, -9.35),
    avatarPos: new THREE.Vector3(-2.45, 0.0, -8.45),
    avatarYaw: Math.PI * 0.80,
  },
  bedroom2_overview: {
    room: 'bedroom_2',
    fov: 62,
    pos: new THREE.Vector3(0.95, 1.88, -6.22),
    target: new THREE.Vector3(2.90, 1.24, -9.45),
    avatarPos: new THREE.Vector3(1.55, 0.0, -7.85),
    avatarYaw: Math.PI * 0.68,
  },
};

export function inferRoomKey(x, z) {
  if (z > -3.08) {
    return x <= -2.90 ? 'living_room' : 'bedroom_1';
  }
  if (z > -5.74) {
    return x <= -4.92 ? 'kitchen' : 'hallway';
  }
  if (x <= -4.92) return 'kitchen';
  if (x <= -0.76) return 'bathroom';
  return 'bedroom_2';
}

export function resolveCollisionXZ(nx, nz, radius = AVATAR_RADIUS) {
  let bestX = nx;
  let bestZ = nz;
  let bestDistSq = Infinity;

  for (const zone of WALKABLE_ZONES) {
    const cx = Math.max(zone.minX, Math.min(zone.maxX, nx));
    const cz = Math.max(zone.minZ, Math.min(zone.maxZ, nz));
    const dx = nx - cx;
    const dz = nz - cz;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      bestX = cx;
      bestZ = cz;
    }
  }

  let x = bestX;
  let z = bestZ;

  for (const box of OBSTACLE_BOXES) {
    const minX = box.minX - radius;
    const maxX = box.maxX + radius;
    const minZ = box.minZ - radius;
    const maxZ = box.maxZ + radius;
    if (x > minX && x < maxX && z > minZ && z < maxZ) {
      const dxL = Math.abs(x - minX);
      const dxR = Math.abs(maxX - x);
      const dzT = Math.abs(z - minZ);
      const dzB = Math.abs(maxZ - z);
      const m = Math.min(dxL, dxR, dzT, dzB);
      if (m === dxL) x = minX;
      else if (m === dxR) x = maxX;
      else if (m === dzT) z = minZ;
      else z = maxZ;
    }
  }
  return { x, z };
}

export function buildWalkWaypoints(fromPos, targetPos) {
  const fromRoom = inferRoomKey(fromPos.x, fromPos.z);
  const toRoom = inferRoomKey(targetPos.x, targetPos.z);
  if (fromRoom === toRoom) {
    return [targetPos.clone()];
  }
  const queue = [[fromRoom, []]];
  const visited = new Set([fromRoom]);
  while (queue.length > 0) {
    const [cur, path] = queue.shift();
    if (cur === toRoom) {
      return [...path, targetPos.clone()];
    }
    for (const edge of DOOR_GRAPH[cur] || []) {
      if (!visited.has(edge.to)) {
        visited.add(edge.to);
        queue.push([edge.to, [...path, edge.wp.clone()]]);
      }
    }
  }
  return [targetPos.clone()];
}
