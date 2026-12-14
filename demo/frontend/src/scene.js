import * as THREE from 'three';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { SMAAPass } from 'three/examples/jsm/postprocessing/SMAAPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import {
  DEVICE_CLOSE_RADIUS,
  DEVICE_INTERACT_RADIUS,
  FIXED_CAMERAS,
  PORTAL_BOXES,
  ROOM_ADJACENCY,
  ROOM_BY_KEY,
  ROOM_CONFIGS,
  ROOM_DEVICES,
  buildWalkWaypoints,
  inferRoomKey,
  resolveCollisionXZ,
} from './houseLayout.js';
import { QUALITY_PRESETS } from './presets.js';
import {
  applyBackendVisualsToHouse,
  createHouseDeviceState,
  stepRoomDeviceState,
} from './deviceAnimator.js';

const ROOM_ADJACENCY_SETS = Object.fromEntries(
  Object.entries(ROOM_ADJACENCY).map(([k, list]) => [k, new Set(list)]),
);

const PORTAL_CENTERS = Object.fromEntries(
  Object.entries(PORTAL_BOXES).map(([k, box]) => [k, box.getCenter(new THREE.Vector3())]),
);

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function computeNightMix(hour) {
  const h = ((hour % 24) + 24) % 24;
  if (h >= 8.0 && h <= 16.5) return 0.0;
  if (h > 16.5 && h < 20.5) return smoothstep(16.5, 20.5, h);
  if (h >= 20.5 || h <= 5.0) return 1.0;
  return 1.0 - smoothstep(5.0, 8.0, h);
}

function shortestAngleDiff(current, target) {
  let diff = (target - current) % (Math.PI * 2);
  if (diff > Math.PI) diff -= Math.PI * 2;
  if (diff < -Math.PI) diff += Math.PI * 2;
  return diff;
}

function downscaleTextureIfNeeded(tex, maxDim) {
  if (!tex || !tex.image || !maxDim) return tex;
  const img = tex.image;
  const w = img.width || 0;
  const h = img.height || 0;
  if (w <= maxDim && h <= maxDim) return tex;

  const scale = maxDim / Math.max(w, h);
  const nw = Math.max(1, Math.round(w * scale));
  const nh = Math.max(1, Math.round(h * scale));
  const canvas = document.createElement('canvas');
  canvas.width = nw;
  canvas.height = nh;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.drawImage(img, 0, 0, nw, nh);
    tex.image = canvas;
    tex.needsUpdate = true;
  }
  return tex;
}

export class HouseSceneController {
  constructor(canvas, initialPresetName = 'Balanced') {
    this.canvas = canvas;
    this.presetName = initialPresetName;
    this.preset = QUALITY_PRESETS[initialPresetName] || QUALITY_PRESETS.Balanced;

    const params = new URLSearchParams(window.location.search);
    const texCapRaw = parseInt(params.get('texcap') || '0', 10);
    this.texCapPx = Number.isFinite(texCapRaw) && texCapRaw > 0 ? texCapRaw : 0;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xb9d4eb);
    this.camera = new THREE.PerspectiveCamera(60, window.innerWidth / Math.max(1, window.innerHeight - 34), 0.1, 75);

    this.renderer = null;
    this.composer = null;
    this.bloomPass = null;
    this.smaaPass = null;

    this.sunLight = null;
    this.sunDirOffset = new THREE.Vector3(6.5, 7.5, 3.2);
    this.hemiLight = null;
    this.activeLampLight = null;
    this.sharedNightMixUniform = { value: 1.0 };

    this.rooms = new Map();
    this.sharedTextures = new Map();
    this.allUniqueTextures = new Set();
    this.staticShadowMeshes = [];
    this.extraShadowReceivers = [];
    this.dynamicRoomShadowCasters = [];
    this.clickableMeshesByRoom = new Map();
    this.exteriorRoot = null;
    this.instancedGroupCount = 0;
    this.cullingEnabled = true;
    this.visibleRoomsCount = 0;
    this.culledRoomsCount = 0;

    // Room & device states across 6 zones
    this.currentRoom = 'bedroom_1';
    this.lastActiveCue = 'bedroom';
    this.lastRoomChangeTs = performance.now();
    this.onRoomChange = null;
    this.onProximityChange = null;
    this.onDeviceSelect = null;
    this.onDeviceTooFar = null;
    this.onDeviceClose = null;
    this.onAutoDisableHigh = null;
    this.onPostRender = null;

    this.nearbyDevice = null;
    this.selectedDevice = null;
    this.deviceRing = null;

    this.hourOfDay = 22.5;
    this._lastAppliedHour = -1;
    this.deviceState = createHouseDeviceState(22.5);
    this._undoMacroSlot = { snapshot: null };

    // Avatar locomotion state
    this.avatarRoot = null;
    this.avatarMixer = null;
    this.idleAction = null;
    this.walkAction = null;
    this.activeClip = 'Idle';
    this.avatarPos = new THREE.Vector3(-1.15, 0.0, 0.25);
    this.avatarVel = new THREE.Vector3(0, 0, 0);
    this.avatarYaw = Math.PI * 0.68;
    this.walkQueue = [];
    this.walkMarker = null;
    this.keys = new Set();

    // Spring-damper follow camera
    this.camCurrentPos = new THREE.Vector3(-2.35, 1.82, 2.20);
    this.camCurrentLook = new THREE.Vector3(0.40, 1.20, -0.60);
    this.orbitYaw = 0.0;
    this.orbitPitch = 0.25;
    this.isDragging = false;
    this.fixedCameraName = null;

    // Frame timing circular buffer & >25ms spike log (zero per-frame shift/slice/reduce allocs)
    this.maxSamples = 1500;
    this._ftRing = new Float64Array(this.maxSamples);
    this._ftSortScratch = new Float64Array(this.maxSamples);
    this._ftCount = 0;
    this._ftHead = 0;
    this.framesOver25MsCount = 0;
    this.framesOver25MsTransitionCount = 0;
    this.framesOver25MsRandomCount = 0;
    this.framesOver25MsEvents = [];
    this.roomTransitionCount = 0;
    this.benchStartTs = performance.now();
    this.loadTimeMs = 0;
    this.compileTimeMs = 0;
    this.lastTimestamp = 0;
    this._rafId = 0;
    this._frustum = new THREE.Frustum();
    this._projScreenMatrix = new THREE.Matrix4();

    // Reusable scratch objects for zero-GC render loop
    this._tmpForward = new THREE.Vector3();
    this._tmpUp = new THREE.Vector3(0, 1, 0);
    this._tmpRight = new THREE.Vector3();
    this._tmpWish = new THREE.Vector3();
    this._tmpClampedPos = new THREE.Vector3();
    this._tmpDesiredLook = new THREE.Vector3();
    this._tmpWalkDest = new THREE.Vector3();
    this._tmpFloorHit = new THREE.Vector3();
    this._tmpVecA = new THREE.Vector3();
    this._tmpNdc = new THREE.Vector2();
    this._tmpBox = new THREE.Box3();
    this._colDaySun = new THREE.Color(0xfff4e0);
    this._colNightSun = new THREE.Color(0x88b3f7);
    this._colDaySky = new THREE.Color(0xbcd6ec);
    this._colNightSky = new THREE.Color(0x0a1020);
    this._lastSunCx = NaN;
    this._lastSunCz = NaN;
    this._lastSunDirX = NaN;
    this._lastCullKey = '';
    this._lastShadowUpdateMs = -Infinity;
    this._lastUniqueTexCount = -1;
    this._cachedVramStats = { uniqueTextures: 0, rendererTextures: 0, vramMb: 4.0 };

    this.raycaster = new THREE.Raycaster();
    this.floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  }

  get frameTimesMs() {
    const out = new Array(this._ftCount);
    const start = (this._ftHead - this._ftCount + this.maxSamples) % this.maxSamples;
    for (let i = 0; i < this._ftCount; i += 1) {
      out[i] = this._ftRing[(start + i) % this.maxSamples];
    }
    return out;
  }

  set frameTimesMs(arr) {
    const list = Array.isArray(arr) ? arr : [];
    const n = Math.min(list.length, this.maxSamples);
    const off = list.length - n;
    for (let i = 0; i < n; i += 1) {
      this._ftRing[i] = Number(list[off + i]) || 0;
    }
    this._ftCount = n;
    this._ftHead = n % this.maxSamples;
  }

  async init(onStatus) {
    const t0 = performance.now();
    this._initRenderer();
    this._initLights();
    this._initMarkers();
    this._bindInputs();

    onStatus('Loading CC0 HDRI & 12 Day/Night 1024px room lightmaps…');
    const texLoader = new THREE.TextureLoader();
    const hdrLoader = new HDRLoader();
    const pmrem = new THREE.PMREMGenerator(this.renderer);

    const hdrPromise = hdrLoader.loadAsync('/assets/env/small_empty_room_3_1k.hdr');
    const lmPromises = ROOM_CONFIGS.map(async (cfg) => {
      const [dayLm, nightLm] = await Promise.all([
        texLoader.loadAsync(cfg.dayLmUrl),
        texLoader.loadAsync(cfg.nightLmUrl),
      ]);
      for (const lm of [dayLm, nightLm]) {
        lm.flipY = false;
        lm.channel = 1;
        lm.colorSpace = THREE.SRGBColorSpace;
        if (this.texCapPx > 0) {
          downscaleTextureIfNeeded(lm, this.texCapPx);
        }
        lm.needsUpdate = true;
      }
      return [cfg.key, { dayLm, nightLm }];
    });

    const [hdrTex, lmEntries] = await Promise.all([hdrPromise, Promise.all(lmPromises)]);
    const lightmapsByRoom = new Map(lmEntries);

    const envRT = pmrem.fromEquirectangular(hdrTex);
    this.scene.environment = envRT.texture;
    hdrTex.dispose();
    pmrem.dispose();

    onStatus('Loading 6 Draco room GLBs, shared exterior & CC0 avatar…');
    const dracoLoader = new DRACOLoader();
    dracoLoader.setDecoderPath('/draco/gltf/');
    const gltfLoader = new GLTFLoader();
    gltfLoader.setDRACOLoader(dracoLoader);

    const [roomGltfs, extGltf, avatarGltf] = await Promise.all([
      Promise.all(ROOM_CONFIGS.map((cfg) => gltfLoader.loadAsync(cfg.glbUrl))),
      gltfLoader.loadAsync('/assets/shared_exterior.glb'),
      gltfLoader.loadAsync('/assets/avatar.glb'),
    ]);
    dracoLoader.dispose();

    this._setupExteriorScene(extGltf.scene);
    ROOM_CONFIGS.forEach((cfg, idx) => {
      const { dayLm, nightLm } = lightmapsByRoom.get(cfg.key);
      this._setupRoomScene(cfg, roomGltfs[idx].scene, dayLm, nightLm);
    });
    this._setupAvatar(avatarGltf);

    const params = new URLSearchParams(window.location.search);
    const camParam = params.get('camera');
    if (camParam && FIXED_CAMERAS[camParam]) {
      this.setFixedCamera(camParam);
    }

    this._syncActiveRoomLight();
    this.setHourOfDay(this.hourOfDay);

    onStatus('Pre-compiling WebGL shaders & uploading room textures (compileAsync)…');
    await this._precompileAllRooms();

    this._updateRoomCulling();
    this._updateProximity();
    this.loadTimeMs = performance.now() - t0;
    this.lastTimestamp = performance.now();
    this._startLoop();
    return this.loadTimeMs;
  }

  async _precompileAllRooms() {
    const tc0 = performance.now();
    for (const room of this.rooms.values()) {
      room.root.visible = true;
    }
    if (this.walkMarker) this.walkMarker.visible = true;
    if (this.deviceRing) this.deviceRing.visible = true;
    for (const tex of this.allUniqueTextures) {
      this.renderer.initTexture(tex);
    }
    await this.renderer.compileAsync(this.scene, this.camera);
    const savedPos = this.camera.position.clone();
    const savedQuat = this.camera.quaternion.clone();
    for (const key of [
      'bedroom_overview',
      'living_overview',
      'kitchen_overview',
      'hallway_overview',
      'bathroom_overview',
      'bedroom2_overview',
    ]) {
      const fc = FIXED_CAMERAS[key];
      if (!fc) continue;
      this.camera.position.copy(fc.pos);
      this.camera.lookAt(fc.target);
      this.renderer.render(this.scene, this.camera);
    }
    this.camera.position.copy(savedPos);
    this.camera.quaternion.copy(savedQuat);
    if (this.walkMarker) this.walkMarker.visible = false;
    if (this.deviceRing) this.deviceRing.visible = false;
    this.compileTimeMs = performance.now() - tc0;
  }

  _initRenderer() {
    if (this.renderer) {
      this.renderer.dispose();
    }
    const width = window.innerWidth;
    const height = Math.max(1, window.innerHeight - 34);

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: this.preset.antialias,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(
      Math.min(window.devicePixelRatio || 1, this.preset.maxPixelRatio) * (this.preset.renderScale || 1.0),
    );
    this.renderer.setSize(width, height, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = this.preset.shadows;
    this.renderer.shadowMap.type = this.preset.shadowType || THREE.PCFShadowMap;
    this.renderer.shadowMap.autoUpdate = this.presetName === 'High';
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.info.autoReset = false;

    this._rebuildComposer(width, height);
  }

  _rebuildComposer(width, height) {
    this.bloomPass = null;
    this.smaaPass = null;
    if (this.composer) {
      this.composer.dispose();
      this.composer = null;
    }
    if (!this.preset.postProcess) return;

    const pr = this.renderer.getPixelRatio();
    const comp = new EffectComposer(this.renderer);
    comp.setPixelRatio(pr);
    comp.setSize(width, height);
    comp.addPass(new RenderPass(this.scene, this.camera));

    if (this.preset.useBloom && this.preset.bloomStrength > 0) {
      const bloom = new UnrealBloomPass(
        new THREE.Vector2(width * pr, height * pr),
        this.preset.bloomStrength,
        this.preset.bloomRadius,
        this.preset.bloomThreshold,
      );
      comp.addPass(bloom);
      this.bloomPass = bloom;
    }

    const smaa = new SMAAPass(width * pr, height * pr);
    comp.addPass(smaa);
    comp.addPass(new OutputPass());

    this.composer = comp;
    this.smaaPass = smaa;
  }

  setPreset(name) {
    if (!QUALITY_PRESETS[name]) return;
    this.presetName = name;
    this.preset = QUALITY_PRESETS[name];
    const width = window.innerWidth;
    const height = Math.max(1, window.innerHeight - 34);
    this.renderer.setPixelRatio(
      Math.min(window.devicePixelRatio || 1, this.preset.maxPixelRatio) * (this.preset.renderScale || 1.0),
    );
    this.renderer.setSize(width, height, false);
    this.renderer.shadowMap.enabled = this.preset.shadows;
    this.renderer.shadowMap.type = this.preset.shadowType || THREE.PCFShadowMap;
    this.renderer.shadowMap.autoUpdate = name === 'High';
    this.renderer.shadowMap.needsUpdate = true;

    const allowStaticCasters = name === 'High';
    for (const mesh of this.staticShadowMeshes) {
      mesh.castShadow = allowStaticCasters;
    }
    for (const mesh of this.extraShadowReceivers) {
      mesh.receiveShadow = allowStaticCasters;
    }
    for (const mesh of this.dynamicRoomShadowCasters) {
      mesh.castShadow = allowStaticCasters;
    }

    if (this.sunLight) {
      this.sunLight.castShadow = this.preset.shadows;
      this.sunLight.shadow.mapSize.set(this.preset.shadowMapSize, this.preset.shadowMapSize);
      if (this.sunLight.shadow.map) {
        this.sunLight.shadow.map.dispose();
        this.sunLight.shadow.map = null;
      }
    }
    if (this.activeLampLight) {
      this.activeLampLight.castShadow = false;
    }
    this._lastCullKey = '';
    this._rebuildComposer(width, height);
    this._updateRoomCulling();
  }

  _initLights() {
    this.hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x475569, 0.5);
    this.scene.add(this.hemiLight);

    this.sunLight = new THREE.DirectionalLight(0xfff4e0, 2.2);
    this.sunLight.position.set(5.5, 7.5, 3.2);
    this.sunLight.castShadow = this.preset.shadows;
    this.sunLight.shadow.mapSize.set(this.preset.shadowMapSize, this.preset.shadowMapSize);
    this.sunLight.shadow.camera.near = 0.5;
    this.sunLight.shadow.camera.far = 26;
    const d = 3.8;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0008;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    this.activeLampLight = new THREE.PointLight(0xffb86c, 2.8, 3.6, 2.0);
    this.activeLampLight.castShadow = false;
    this.scene.add(this.activeLampLight);
  }

  _initMarkers() {
    const geo = new THREE.RingGeometry(0.16, 0.22, 24);
    geo.rotateX(-Math.PI / 2);
    const mat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78 });
    this.walkMarker = new THREE.Mesh(geo, mat);
    this.walkMarker.position.y = 0.025;
    this.walkMarker.visible = false;
    this.scene.add(this.walkMarker);

    const dGeo = new THREE.RingGeometry(0.28, 0.36, 28);
    dGeo.rotateX(-Math.PI / 2);
    const dMat = new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.85 });
    this.deviceRing = new THREE.Mesh(dGeo, dMat);
    this.deviceRing.position.y = 0.03;
    this.deviceRing.visible = false;
    this.scene.add(this.deviceRing);
  }

  _deduplicateMaterialTextures(mat) {
    if (!mat) return;
    const slots = ['map', 'normalMap', 'roughnessMap', 'metalnessMap'];
    for (const slot of slots) {
      const tex = mat[slot];
      if (!tex) continue;
      if (this.texCapPx > 0) {
        downscaleTextureIfNeeded(tex, this.texCapPx);
      }
      const key = `${mat.name}::${slot}`;
      if (this.sharedTextures.has(key)) {
        const canonical = this.sharedTextures.get(key);
        if (canonical !== tex) {
          mat[slot] = canonical;
          tex.dispose();
        }
      } else {
        this.sharedTextures.set(key, tex);
        this.allUniqueTextures.add(tex);
      }
    }
  }

  _setupExteriorScene(root) {
    this.exteriorRoot = root;
    root.traverse((obj) => {
      if (!obj.isMesh) return;
      const isStatic = !obj.name.includes('Hedge');
      if (isStatic) this.staticShadowMeshes.push(obj);
      obj.castShadow = this.presetName === 'High' && !obj.name.includes('Patio');
      obj.receiveShadow = true;
      this._deduplicateMaterialTextures(obj.material);
    });
    this.scene.add(root);
  }

  _convertInstancedGroups(root) {
    root.updateMatrixWorld(true);
    const buckets = new Map();
    const toRemove = [];

    root.traverse((obj) => {
      if (!obj.isMesh || !obj.userData || !obj.userData.instance_group) return;
      const matName = obj.material ? obj.material.name : 'Default';
      const bucketKey = `${obj.userData.instance_group}::${matName}`;
      if (!buckets.has(bucketKey)) {
        buckets.set(bucketKey, []);
      }
      buckets.get(bucketKey).push(obj);
    });

    for (const [bucketKey, meshes] of buckets.entries()) {
      if (meshes.length === 0) continue;
      const sample = meshes[0];
      this._deduplicateMaterialTextures(sample.material);
      const im = new THREE.InstancedMesh(sample.geometry, sample.material, meshes.length);
      im.name = `InstancedMesh_${bucketKey}`;
      im.castShadow = false;
      im.receiveShadow = true;
      meshes.forEach((m, i) => {
        im.setMatrixAt(i, m.matrixWorld);
        toRemove.push(m);
      });
      im.instanceMatrix.needsUpdate = true;
      root.add(im);
      this.instancedGroupCount += 1;
    }

    for (const m of toRemove) {
      if (m.parent) m.parent.remove(m);
    }
  }

  _setupRoomScene(cfg, root, dayLm, nightLm) {
    this._convertInstancedGroups(root);
    this.scene.add(root);
    this.allUniqueTextures.add(dayLm);
    this.allUniqueTextures.add(nightLm);

    const nightUniform = { value: nightLm };
    const clickableMeshes = [];
    const roomDevs = ROOM_DEVICES[cfg.key] || [];
    const curtains = [];

    const state = {
      key: cfg.key,
      label: cfg.label,
      cfg,
      root,
      boundsBox: new THREE.Box3().setFromObject(root),
      lampShadeMat: null,
      lampBulbMat: null,
      fanRotor: null,
      louvre: null,
      acLedMat: null,
      tvScreenMat: null,
      doorBolt: null,
      boltBaseZ: null,
      doorLockLedMat: null,
      _lastDoorLocked: null,
      curtains,
    };

    root.traverse((obj) => {
      if (cfg.fanRotorName && obj.name === cfg.fanRotorName) state.fanRotor = obj;
      if (cfg.louvreName && obj.name === cfg.louvreName) state.louvre = obj;
      if (obj.name === 'Hall_DoorLock_Bolt') {
        state.doorBolt = obj;
        state.boltBaseZ = obj.position.z;
      }

      if (obj.name.includes('Curtain_L') || obj.name.includes('Curtain_R')) {
        const isEastWall = obj.name.startsWith('Bedroom_Curtain') || obj.name.startsWith('Bedroom2_Curtain');
        const axis = isEastWall ? 'z' : 'x';
        const isL = obj.name.endsWith('_L');
        // Slide inward toward window midpoint when closing (open=1 -> closed=0)
        const slideDir = isEastWall ? (isL ? 1.0 : -1.0) : isL ? 1.0 : -1.0;
        curtains.push({
          obj,
          axis,
          restCoord: obj.position[axis],
          slideOffset: slideDir * 0.44,
        });
      }

      if (!obj.isMesh) return;

      for (const dev of roomDevs) {
        if (dev.prefixes.some((pfx) => obj.name.startsWith(pfx))) {
          obj.userData.deviceMeta = { roomKey: cfg.key, ...dev };
          clickableMeshes.push(obj);
          break;
        }
      }

      const mat = obj.material;
      this._deduplicateMaterialTextures(mat);

      const isGlass =
        mat && (mat.name === 'Mat_WindowGlass' || mat.name === 'Mat_ShowerGlass' || mat.name === 'Mat_FrostedGlass');
      const isDynamicPart =
        obj.name.includes('Fan') || obj.name.includes('Door_Leaf') || obj.name.includes('Louvre');

      if (!isGlass && !isDynamicPart && !obj.name.includes('Floor') && !obj.name.includes('Rug') && !obj.name.includes('Ceiling')) {
        this.staticShadowMeshes.push(obj);
        obj.castShadow = this.presetName === 'High';
      } else {
        if (isDynamicPart) {
          this.dynamicRoomShadowCasters.push(obj);
        }
        obj.castShadow = isDynamicPart && this.presetName === 'High';
      }
      const isGroundOrRug =
        obj.name.includes('Floor') ||
        obj.name.includes('Tile') ||
        obj.name.includes('Rug') ||
        obj.name.includes('Threshold') ||
        (mat && (mat.name === 'Mat_OakFloor' || mat.name === 'Mat_KitchenTile' || mat.name === 'Mat_BathTile' || mat.name.startsWith('Mat_Rug')));
      if (!isGlass && !isGroundOrRug) {
        this.extraShadowReceivers.push(obj);
        obj.receiveShadow = this.presetName === 'High';
      } else {
        obj.receiveShadow = !isGlass;
      }

      if (mat && mat.name === 'Mat_LampShade') {
        state.lampShadeMat = mat;
        mat.emissive = new THREE.Color(0xffc778);
        mat.emissiveIntensity = 1.25;
      } else if (mat && mat.name === 'Mat_LampBulb') {
        state.lampBulbMat = mat;
        mat.emissive = new THREE.Color(0xffd79a);
        mat.emissiveIntensity = 3.8;
      } else if (mat && mat.name === 'Mat_AC_LED') {
        state.acLedMat = mat;
        mat.emissive = new THREE.Color(0x22c55e);
        mat.emissiveIntensity = 0.25;
      } else if (mat && mat.name === 'Mat_TVScreen') {
        state.tvScreenMat = mat;
        mat.emissive = new THREE.Color(0x2563eb);
        mat.emissiveIntensity = 0.0;
      } else if (mat && mat.name === 'Mat_DoorLock_LED') {
        state.doorLockLedMat = mat;
        mat.emissive = new THREE.Color(0x16a34a);
        mat.emissiveIntensity = 2.0;
      }

      if (mat && obj.geometry && obj.geometry.attributes.uv1 && !isGlass) {
        mat.lightMap = dayLm;
        mat.lightMapIntensity = 1.15;
        mat.customProgramCacheKey = () => `day_night_lm_${cfg.key}`;
        mat.onBeforeCompile = (shader) => {
          shader.uniforms.uNightLightMap = nightUniform;
          shader.uniforms.uNightMix = this.sharedNightMixUniform;
          shader.fragmentShader =
            'uniform sampler2D uNightLightMap;\nuniform float uNightMix;\n' +
            shader.fragmentShader.replace(
              'vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );',
              'vec4 lightMapTexel = mix(texture2D( lightMap, vLightMapUv ), texture2D( uNightLightMap, vLightMapUv ), uNightMix);',
            );
        };
        mat.needsUpdate = true;
      }
    });

    this.clickableMeshesByRoom.set(cfg.key, clickableMeshes);
    this.rooms.set(cfg.key, state);
  }

  _setupAvatar(gltf) {
    this.avatarRoot = gltf.scene;
    this.avatarRoot.position.copy(this.avatarPos);
    this.avatarRoot.rotation.y = this.avatarYaw;
    this.avatarRoot.traverse((obj) => {
      if (obj.isMesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        this._deduplicateMaterialTextures(obj.material);
      }
    });
    this.scene.add(this.avatarRoot);

    this.avatarMixer = new THREE.AnimationMixer(this.avatarRoot);
    const clips = gltf.animations || [];
    const idleClip = clips.find((c) => c.name.toLowerCase().includes('idle')) || clips[0];
    const walkClip = clips.find((c) => c.name.toLowerCase().includes('walk')) || clips[1] || clips[0];

    if (idleClip) {
      this.idleAction = this.avatarMixer.clipAction(idleClip);
      this.idleAction.play();
    }
    if (walkClip) {
      this.walkAction = this.avatarMixer.clipAction(walkClip);
      this.walkAction.play();
      this.walkAction.setEffectiveWeight(0);
    }
  }

  _updateSunFrustum() {
    if (!this.sunLight) return;
    const span = 7.6;
    const step = span / Math.max(512, this.preset.shadowMapSize);
    const cx = Math.round(this.avatarPos.x / step) * step;
    const cz = Math.round(this.avatarPos.z / step) * step;
    if (cx === this._lastSunCx && cz === this._lastSunCz && this.sunDirOffset.x === this._lastSunDirX) {
      return;
    }
    this._lastSunCx = cx;
    this._lastSunCz = cz;
    this._lastSunDirX = this.sunDirOffset.x;
    this.sunLight.target.position.set(cx, 0, cz);
    this.sunLight.position.set(cx + this.sunDirOffset.x, this.sunDirOffset.y, cz + this.sunDirOffset.z);
    this.sunLight.target.updateMatrixWorld();
    if (this.renderer && !this.renderer.shadowMap.autoUpdate) {
      this.renderer.shadowMap.needsUpdate = true;
    }
  }

  setHourOfDay(hour) {
    if (Math.abs(hour - this._lastAppliedHour) < 0.0005 && this.sunLight) return;
    this.hourOfDay = hour;
    const nightMix = computeNightMix(hour);
    this.sharedNightMixUniform.value = nightMix;
    if (!this.sunLight) return;
    this._lastAppliedHour = hour;

    const angle = ((hour - 6.0) / 12.0) * Math.PI;
    const sunX = Math.cos(angle) * 7.0;
    const sunY = Math.max(2.0, Math.sin(angle) * 7.5);
    this.sunDirOffset.set(Math.max(1.8, sunX), sunY, 3.2);
    this._updateSunFrustum();

    this.sunLight.intensity = THREE.MathUtils.lerp(2.3, 0.14, nightMix);
    this.sunLight.color.copy(this._colDaySun).lerp(this._colNightSun, nightMix);

    this.hemiLight.intensity = THREE.MathUtils.lerp(0.54, 0.14, nightMix);
    this.scene.environmentIntensity = THREE.MathUtils.lerp(0.55, 0.08, nightMix);

    this.scene.background.copy(this._colDaySky).lerp(this._colNightSky, nightMix);
  }

  _syncActiveRoomLight() {
    const room = this.rooms.get(this.currentRoom);
    if (!room || !this.activeLampLight) return;
    this.activeLampLight.position.copy(room.cfg.lampLightPos);
    this.activeLampLight.distance = room.cfg.lampLightDistance;
  }

  _setCurrentRoom(roomKey) {
    if (!ROOM_BY_KEY.has(roomKey) || roomKey === this.currentRoom) return;
    this.currentRoom = roomKey;
    this.lastRoomChangeTs = performance.now();
    this.roomTransitionCount += 1;
    const meta = ROOM_BY_KEY.get(roomKey);
    if (meta && meta.cueRoom) {
      this.lastActiveCue = meta.cueRoom;
    }
    this._lastCullKey = '';
    this._syncActiveRoomLight();
    this._updateProximity();
    if (this.onRoomChange) this.onRoomChange(roomKey);
  }

  _updateProximity() {
    const devs = ROOM_DEVICES[this.currentRoom] || [];
    let best = null;
    let bestDist = Infinity;

    for (const dev of devs) {
      const dist = Math.hypot(this.avatarPos.x - dev.pos[0], this.avatarPos.z - dev.pos[1]);
      if (dist <= DEVICE_INTERACT_RADIUS && dist < bestDist) {
        best = { roomKey: this.currentRoom, ...dev, distance: dist };
        bestDist = dist;
      }
    }

    const prevKey = this.nearbyDevice ? `${this.nearbyDevice.roomKey}:${this.nearbyDevice.id}` : '';
    const nextKey = best ? `${best.roomKey}:${best.id}` : '';
    this.nearbyDevice = best;

    if (this.deviceRing) {
      if (this.selectedDevice && this.selectedDevice.roomKey === this.currentRoom) {
        this.deviceRing.position.set(this.selectedDevice.pos[0], 0.03, this.selectedDevice.pos[1]);
        this.deviceRing.material.color.setHex(0xfacc15);
        this.deviceRing.visible = true;
      } else if (best) {
        this.deviceRing.position.set(best.pos[0], 0.03, best.pos[1]);
        this.deviceRing.material.color.setHex(0x34d399);
        this.deviceRing.visible = true;
      } else {
        this.deviceRing.visible = false;
      }
    }

    if (this.selectedDevice) {
      const selDist = Math.hypot(
        this.avatarPos.x - this.selectedDevice.pos[0],
        this.avatarPos.z - this.selectedDevice.pos[1],
      );
      if (this.selectedDevice.roomKey !== this.currentRoom || selDist > DEVICE_CLOSE_RADIUS || this.currentRoom === 'bathroom') {
        this.clearSelectedDevice();
      }
    }

    if (prevKey !== nextKey && this.onProximityChange) {
      this.onProximityChange(best);
    }
  }

  selectNearbyDevice() {
    if (!this.nearbyDevice) return false;
    return this.selectDevice(this.nearbyDevice);
  }

  selectDevice(dev) {
    if (!dev || dev.roomKey !== this.currentRoom) return false;
    const dist = Math.hypot(this.avatarPos.x - dev.pos[0], this.avatarPos.z - dev.pos[1]);
    if (dist > DEVICE_INTERACT_RADIUS) {
      if (this.onDeviceTooFar) this.onDeviceTooFar(dev, dist);
      return false;
    }
    this.selectedDevice = { ...dev, distance: dist };
    this._updateProximity();
    if (this.onDeviceSelect) this.onDeviceSelect(this.selectedDevice);
    return true;
  }

  clearSelectedDevice() {
    if (!this.selectedDevice) return;
    this.selectedDevice = null;
    if (this.deviceRing && !this.nearbyDevice) {
      this.deviceRing.visible = false;
    }
    if (this.onDeviceClose) this.onDeviceClose();
  }

  getActiveRoomInfo() {
    const meta = ROOM_BY_KEY.get(this.currentRoom);
    return {
      physicalKey: this.currentRoom,
      backendRoomKey: meta ? meta.backendRoomKey : this.currentRoom,
      label: meta ? meta.label : this.currentRoom,
      hasDevices: meta ? meta.hasDevices : true,
      cueRoom: (meta && meta.cueRoom) || this.lastActiveCue,
      nearbyDevice: this.nearbyDevice,
      selectedDevice: this.selectedDevice,
    };
  }

  getDeviceScreenPoint(roomKey, devId) {
    const clickables = this.clickableMeshesByRoom.get(roomKey) || [];
    const mesh =
      clickables.find((m) => m.userData?.deviceMeta?.id === devId && /Shade|Blade|Screen|Panel/i.test(m.name)) ||
      clickables.find((m) => m.userData?.deviceMeta?.id === devId);
    if (!mesh || !this.camera || !this.canvas) return null;
    this._tmpBox.setFromObject(mesh).getCenter(this._tmpVecA);
    this._tmpVecA.project(this.camera);
    const rect = this.canvas.getBoundingClientRect();
    return [
      rect.left + (this._tmpVecA.x * 0.5 + 0.5) * rect.width,
      rect.top + (-this._tmpVecA.y * 0.5 + 0.5) * rect.height,
    ];
  }

  applyDeviceVisuals(visuals, pressEvent = null, isInitialSync = false) {
    applyBackendVisualsToHouse(
      this.deviceState,
      this._undoMacroSlot,
      visuals,
      this.currentRoom,
      pressEvent,
      isInitialSync,
    );
  }

  setRoomLampLevel(roomKey, level) {
    if (this.deviceState[roomKey]) {
      this.deviceState[roomKey].lampLevel = Math.max(0.0, Math.min(1.0, Number(level)));
    }
  }

  setRoomLampOn(roomKey, on) {
    this.setRoomLampLevel(roomKey, on ? 1.0 : 0.0);
  }

  setLampLevel(level) {
    this.setRoomLampLevel(this.currentRoom, level);
  }

  setLampOn(on) {
    this.setRoomLampOn(this.currentRoom, on);
  }

  get lampLevel() {
    return Number(this.deviceState[this.currentRoom]?.lampLevel ?? 0.0);
  }

  get lampOn() {
    return this.lampLevel > 0.05;
  }

  setFanOn(on) {
    if (this.deviceState[this.currentRoom]) this.deviceState[this.currentRoom].fanOn = Boolean(on);
  }

  get fanOn() {
    return Boolean(this.deviceState[this.currentRoom]?.fanOn);
  }

  setTvOn(on) {
    this.deviceState.living_room.tvOn = Boolean(on);
  }

  get tvOn() {
    return Boolean(this.deviceState.living_room.tvOn);
  }

  setAcOn(on) {
    if (this.deviceState[this.currentRoom]) this.deviceState[this.currentRoom].acOn = Boolean(on);
  }

  get acOn() {
    return Boolean(this.deviceState[this.currentRoom]?.acOn);
  }

  setCurtainsOpen(openVal) {
    const val = Math.max(0.0, Math.min(1.0, Number(openVal)));
    if (this.deviceState[this.currentRoom] && 'curtainsOpen' in this.deviceState[this.currentRoom]) {
      this.deviceState[this.currentRoom].curtainsOpen = val;
    } else {
      for (const rk of ['bedroom_1', 'living_room', 'kitchen', 'bedroom_2']) {
        this.deviceState[rk].curtainsOpen = val;
      }
    }
  }

  get curtainsOpen() {
    const ds = this.deviceState[this.currentRoom];
    if (ds && 'curtainsOpen' in ds) return ds.curtainsOpen;
    return this.deviceState.bedroom_1.curtainsOpen;
  }

  setDoorLocked(locked) {
    this.deviceState.hallway.doorLocked = Boolean(locked);
  }

  get doorLocked() {
    return Boolean(this.deviceState.hallway.doorLocked);
  }

  setFixedCamera(name) {
    if (!name || !FIXED_CAMERAS[name]) {
      this.fixedCameraName = null;
      if (this.camera.fov !== 60) {
        this.camera.fov = 60;
        this.camera.updateProjectionMatrix();
      }
      return;
    }
    this.fixedCameraName = name;
    this._lastCullKey = '';
    const fc = FIXED_CAMERAS[name];
    const targetFov = fc.fov || 60;
    if (this.camera.fov !== targetFov) {
      this.camera.fov = targetFov;
      this.camera.updateProjectionMatrix();
    }
    this.camera.position.copy(fc.pos);
    this.camera.lookAt(fc.target);
    if (fc.avatarPos) {
      this.placeAvatar(fc.avatarPos.x, fc.avatarPos.z, fc.avatarYaw ?? null);
    } else if (fc.room) {
      this._setCurrentRoom(fc.room);
    }
    this._updateRoomCulling();
  }

  placeAvatar(x, z, yaw = null) {
    const safe = resolveCollisionXZ(x, z);
    this.avatarPos.set(safe.x, 0.0, safe.z);
    if (this.avatarRoot) {
      this.avatarRoot.position.copy(this.avatarPos);
      if (yaw !== null) {
        this.avatarYaw = yaw;
        this.avatarRoot.rotation.y = yaw;
      }
    }
    this.walkQueue = [];
    if (this.walkMarker) this.walkMarker.visible = false;
    this._setCurrentRoom(inferRoomKey(safe.x, safe.z));
    this._updateProximity();
    this._updateSunFrustum();
    if (this.renderer && !this.renderer.shadowMap.autoUpdate) {
      this.renderer.shadowMap.needsUpdate = true;
    }
  }

  walkToPoint(x, z) {
    const safe = resolveCollisionXZ(x, z);
    this._tmpWalkDest.set(safe.x, 0.0, safe.z);
    this.walkQueue = buildWalkWaypoints(this.avatarPos, this._tmpWalkDest);
    if (this.walkMarker) {
      this.walkMarker.position.set(safe.x, 0.025, safe.z);
      this.walkMarker.visible = true;
    }
  }

  resetPerfSamples() {
    this._ftCount = 0;
    this._ftHead = 0;
    this.framesOver25MsCount = 0;
    this.framesOver25MsTransitionCount = 0;
    this.framesOver25MsRandomCount = 0;
    this.framesOver25MsEvents = [];
    this.roomTransitionCount = 0;
    this.benchStartTs = performance.now();
  }

  getGpuVramStats() {
    const texCount = this.allUniqueTextures.size;
    const renCount = this.renderer ? this.renderer.info.memory.textures : 0;
    if (texCount !== this._lastUniqueTexCount) {
      let totalBytes = 4 * 1024 * 1024;
      for (const tex of this.allUniqueTextures) {
        const w = tex.image?.width || 0;
        const h = tex.image?.height || 0;
        if (w > 0 && h > 0) {
          totalBytes += w * h * 4 * (4 / 3);
        }
      }
      this._lastUniqueTexCount = texCount;
      this._cachedVramStats = {
        uniqueTextures: texCount,
        rendererTextures: renCount,
        vramMb: Number((totalBytes / (1024 * 1024)).toFixed(2)),
      };
    } else {
      this._cachedVramStats.rendererTextures = renCount;
    }
    return this._cachedVramStats;
  }

  _bindInputs() {
    window.addEventListener('keydown', (e) => {
      if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT')) return;
      this.keys.add(e.code);
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) {
        this.walkQueue = [];
        this.walkMarker.visible = false;
      }
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.code));

    let downX = 0;
    let downY = 0;
    this.canvas.addEventListener('pointerdown', (e) => {
      this.isDragging = true;
      downX = e.clientX;
      downY = e.clientY;
    });
    window.addEventListener('pointermove', (e) => {
      if (!this.isDragging) return;
      this.orbitYaw -= e.movementX * 0.005;
      this.orbitPitch = Math.max(0.08, Math.min(0.65, this.orbitPitch + e.movementY * 0.004));
    });
    window.addEventListener('pointerup', (e) => {
      if (!this.isDragging) return;
      this.isDragging = false;
      const moved = Math.hypot(e.clientX - downX, e.clientY - downY);
      if (moved < 6) {
        this._handleViewportClick(e);
      }
    });

    window.addEventListener('resize', () => {
      const width = window.innerWidth;
      const height = Math.max(1, window.innerHeight - 34);
      this.camera.aspect = width / height;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(width, height, false);
      this._rebuildComposer(width, height);
    });
  }

  _handleViewportClick(e) {
    const rect = this.canvas.getBoundingClientRect();
    this._tmpNdc.set(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this._tmpNdc, this.camera);

    const clickables = this.clickableMeshesByRoom.get(this.currentRoom) || [];
    if (clickables.length > 0) {
      const hits = this.raycaster.intersectObjects(clickables, false);
      if (hits.length > 0) {
        const meta = hits[0].object.userData?.deviceMeta;
        if (meta) {
          this.selectDevice(meta);
          return;
        }
      }
    }

    if (this.raycaster.ray.intersectPlane(this.floorPlane, this._tmpFloorHit)) {
      this.walkToPoint(this._tmpFloorHit.x, this._tmpFloorHit.z);
    }
  }

  _updateAvatar(dt) {
    if (!this.avatarRoot) return;
    let moveX = 0;
    let moveZ = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) moveZ -= 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) moveZ += 1;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) moveX -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) moveX += 1;

    const maxSpeed = 2.05;
    let desiredVx = 0;
    let desiredVz = 0;

    if (moveX !== 0 || moveZ !== 0) {
      this.camera.getWorldDirection(this._tmpForward);
      this._tmpForward.y = 0;
      this._tmpForward.normalize();
      this._tmpRight.crossVectors(this._tmpForward, this._tmpUp).normalize();
      this._tmpWish.set(0, 0, 0).addScaledVector(this._tmpForward, -moveZ).addScaledVector(this._tmpRight, moveX).normalize();
      desiredVx = this._tmpWish.x * maxSpeed;
      desiredVz = this._tmpWish.z * maxSpeed;
    } else if (this.walkQueue.length > 0) {
      const target = this.walkQueue[0];
      const dx = target.x - this.avatarPos.x;
      const dz = target.z - this.avatarPos.z;
      const dist = Math.hypot(dx, dz);
      if (dist < 0.16) {
        this.walkQueue.shift();
        if (this.walkQueue.length === 0) {
          this.walkMarker.visible = false;
        }
      } else {
        const ramp = this.walkQueue.length === 1 ? Math.min(1.0, dist / 0.45) : 1.0;
        desiredVx = (dx / dist) * maxSpeed * ramp;
        desiredVz = (dz / dist) * maxSpeed * ramp;
      }
    }

    const accel = 1.0 - Math.exp(-10.0 * dt);
    this.avatarVel.x = THREE.MathUtils.lerp(this.avatarVel.x, desiredVx, accel);
    this.avatarVel.z = THREE.MathUtils.lerp(this.avatarVel.z, desiredVz, accel);

    const speed = Math.hypot(this.avatarVel.x, this.avatarVel.z);
    if (speed > 0.02) {
      const next = resolveCollisionXZ(this.avatarPos.x + this.avatarVel.x * dt, this.avatarPos.z + this.avatarVel.z * dt);
      this.avatarPos.x = next.x;
      this.avatarPos.z = next.z;
      this.avatarRoot.position.copy(this.avatarPos);

      const targetYaw = Math.atan2(this.avatarVel.x, this.avatarVel.z);
      const yawStep = 1.0 - Math.exp(-12.0 * dt);
      this.avatarYaw += shortestAngleDiff(this.avatarYaw, targetYaw) * yawStep;
      this.avatarRoot.rotation.y = this.avatarYaw;

      this._setCurrentRoom(inferRoomKey(this.avatarPos.x, this.avatarPos.z));
      this._updateProximity();
      this._updateSunFrustum();
      if (this.renderer && !this.renderer.shadowMap.autoUpdate && this.lastTimestamp - this._lastShadowUpdateMs >= 45) {
        this._lastShadowUpdateMs = this.lastTimestamp;
        this.renderer.shadowMap.needsUpdate = true;
      }
    }

    const walking = speed > 0.16;
    if (this.idleAction && this.walkAction) {
      if (walking && this.activeClip !== 'Walk') {
        this.activeClip = 'Walk';
        this.walkAction.reset().setEffectiveWeight(1).play();
        this.idleAction.crossFadeTo(this.walkAction, 0.2, true);
      } else if (!walking && this.activeClip !== 'Idle') {
        this.activeClip = 'Idle';
        this.idleAction.reset().setEffectiveWeight(1).play();
        this.walkAction.crossFadeTo(this.idleAction, 0.2, true);
      }
    }
    if (this.avatarMixer) {
      this.avatarMixer.update(dt);
    }
  }

  _updateCamera(dt) {
    if (this.fixedCameraName && FIXED_CAMERAS[this.fixedCameraName]) {
      const fc = FIXED_CAMERAS[this.fixedCameraName];
      this.camera.position.copy(fc.pos);
      this.camera.lookAt(fc.target);
      return;
    }
    const dist = 2.65;
    const desiredCamX = this.avatarPos.x + Math.sin(this.orbitYaw) * Math.cos(this.orbitPitch) * dist;
    const desiredCamY = this.avatarPos.y + 1.15 + Math.sin(this.orbitPitch) * dist;
    const desiredCamZ = this.avatarPos.z + Math.cos(this.orbitYaw) * Math.cos(this.orbitPitch) * dist;

    const safeCam = resolveCollisionXZ(desiredCamX, desiredCamZ, 0.18);
    this._tmpClampedPos.set(safeCam.x, Math.max(0.65, Math.min(2.72, desiredCamY)), safeCam.z);
    this._tmpDesiredLook.set(this.avatarPos.x, 1.05, this.avatarPos.z);

    const k = 1.0 - Math.exp(-7.5 * dt);
    this.camCurrentPos.lerp(this._tmpClampedPos, k);
    this.camCurrentLook.lerp(this._tmpDesiredLook, k);
    this.camera.position.copy(this.camCurrentPos);
    this.camera.lookAt(this.camCurrentLook);
  }

  _updateRoomCulling() {
    const p = this.camera.position;
    const q = this.camera.quaternion;
    const cullKey = `${this.currentRoom}|${this.cullingEnabled ? 1 : 0}|${Math.round(p.x * 200)}|${Math.round(p.y * 200)}|${Math.round(p.z * 200)}|${Math.round(q.x * 200)}|${Math.round(q.y * 200)}`;
    if (cullKey === this._lastCullKey) return;
    this._lastCullKey = cullKey;

    this.camera.updateMatrixWorld();
    this._projScreenMatrix.multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
    this._frustum.setFromProjectionMatrix(this._projScreenMatrix);

    const adjSet = ROOM_ADJACENCY_SETS[this.currentRoom];
    const maxAdj = this.fixedCameraName || this.presetName === 'High' ? 8 : 2;
    let d0 = Infinity;
    let k0 = '';
    let d1 = Infinity;
    let k1 = '';
    let inFrustumCount = 0;

    if (this.cullingEnabled && adjSet) {
      for (const roomKey of adjSet) {
        if (roomKey === this.currentRoom) continue;
        const room = this.rooms.get(roomKey);
        if (!room) continue;
        const pKey = `${this.currentRoom}->${roomKey}`;
        const portalBox = PORTAL_BOXES[pKey];
        if (!this._frustum.intersectsBox(portalBox || room.boundsBox)) continue;
        inFrustumCount += 1;
        if (maxAdj >= 8) continue;
        const ctr = PORTAL_CENTERS[pKey];
        const distSq = ctr
          ? (p.x - ctr.x) * (p.x - ctr.x) + (p.z - ctr.z) * (p.z - ctr.z)
          : 0;
        if (distSq < d0) {
          d1 = d0;
          k1 = k0;
          d0 = distSq;
          k0 = roomKey;
        } else if (distSq < d1) {
          d1 = distSq;
          k1 = roomKey;
        }
      }
    }

    let visible = 0;
    let culled = 0;

    for (const [roomKey, room] of this.rooms.entries()) {
      let show = true;
      if (this.cullingEnabled) {
        if (roomKey === this.currentRoom) {
          show = true;
        } else if (adjSet && adjSet.has(roomKey)) {
          if (maxAdj < 8 && inFrustumCount > maxAdj) {
            show = roomKey === k0 || roomKey === k1;
          } else {
            const portalBox = PORTAL_BOXES[`${this.currentRoom}->${roomKey}`];
            show = this._frustum.intersectsBox(portalBox || room.boundsBox);
          }
        } else {
          show = false;
        }
      }
      room.root.visible = show;
      if (show) visible += 1;
      else culled += 1;
    }

    this.visibleRoomsCount = visible;
    this.culledRoomsCount = culled;
  }

  _updateDevices(dt) {
    for (const [roomKey, room] of this.rooms.entries()) {
      const ds = this.deviceState[roomKey];
      if (!ds) continue;

      stepRoomDeviceState(ds, dt);

      if (roomKey === this.currentRoom && this.activeLampLight) {
        this.activeLampLight.intensity = ds.lampCurrent * room.cfg.lampLightIntensity;
      }

      if (!room.root.visible) continue;

      if (room.lampShadeMat) room.lampShadeMat.emissiveIntensity = ds.lampCurrent * 1.25;
      if (room.lampBulbMat) room.lampBulbMat.emissiveIntensity = ds.lampCurrent * 3.8;

      if (room.fanRotor) {
        room.fanRotor.rotation.y = ds.fanAngle;
      }
      if (room.louvre) {
        room.louvre.rotation.x = ds.acAngle;
      }
      if (room.acLedMat) {
        room.acLedMat.emissiveIntensity = ds.acLedCurrent;
      }
      if (room.tvScreenMat) {
        room.tvScreenMat.emissiveIntensity = ds.tvCurrent;
      }
      if (room.doorBolt !== null && room.boltBaseZ !== null && ds.lockCurrent !== undefined) {
        room.doorBolt.position.z = room.boltBaseZ - ds.lockCurrent * 0.055;
        if (room.doorLockLedMat && room._lastDoorLocked !== ds.doorLocked) {
          room._lastDoorLocked = ds.doorLocked;
          room.doorLockLedMat.emissive.setHex(ds.doorLocked ? 0x16a34a : 0xf59e0b);
        }
      }
      if (room.curtains && room.curtains.length > 0 && ds.curtainCurrent !== undefined) {
        const closedFrac = 1.0 - ds.curtainCurrent;
        for (const c of room.curtains) {
          c.obj.position[c.axis] = c.restCoord + c.slideOffset * closedFrac;
          c.obj.scale[c.axis] = 1.0 + 1.05 * closedFrac;
        }
      }
    }
  }

  _pushFrameTimeSample(dtMs) {
    this._ftRing[this._ftHead] = dtMs;
    this._ftHead = (this._ftHead + 1) % this.maxSamples;
    if (this._ftCount < this.maxSamples) this._ftCount += 1;
  }

  _recent45AvgMs() {
    let sum = 0;
    for (let i = 1; i <= 45; i += 1) {
      const idx = (this._ftHead - i + this.maxSamples) % this.maxSamples;
      sum += this._ftRing[idx];
    }
    return sum / 45;
  }

  _startLoop() {
    const tick = (now) => {
      this._rafId = requestAnimationFrame(tick);
      const rawDtMs = now - this.lastTimestamp;
      this.lastTimestamp = now;
      const dt = Math.min(0.05, Math.max(0.001, rawDtMs / 1000));

      if (rawDtMs > 0 && rawDtMs < 500) {
        this._pushFrameTimeSample(rawDtMs);
        if (rawDtMs > 25.0) {
          this.framesOver25MsCount += 1;
          const isTransition = now - this.lastRoomChangeTs <= 400.0;
          if (isTransition) this.framesOver25MsTransitionCount += 1;
          else this.framesOver25MsRandomCount += 1;

          if (this.framesOver25MsEvents.length < 100) {
            this.framesOver25MsEvents.push({
              elapsedMs: Math.round(now - this.benchStartTs),
              dtMs: Number(rawDtMs.toFixed(1)),
              room: this.currentRoom,
              walking: this.activeClip === 'Walk',
              cause: isTransition ? 'room_transition' : 'random',
            });
          }
        }
      }

      this._updateAvatar(dt);
      this._updateDevices(dt);
      this._updateCamera(dt);
      this._updateRoomCulling();

      const minAutoFps = this.preset.autoDisableBelowFps;
      if ((this.presetName === 'High' || this.presetName === 'Quality') && minAutoFps && this._ftCount >= 45) {
        const recentAvgMs = this._recent45AvgMs();
        if (recentAvgMs > 1000 / minAutoFps) {
          const disabledPreset = this.presetName;
          const avgFps = 1000 / recentAvgMs;
          this.setPreset('Balanced');
          if (this.onAutoDisableHigh) {
            this.onAutoDisableHigh(avgFps, disabledPreset);
          }
        }
      }

      this.renderer.info.reset();
      if (this.composer) {
        this.composer.render(dt);
      } else {
        this.renderer.render(this.scene, this.camera);
      }
      this.lastTriangles = this.renderer.info.render.triangles;
      this.lastCalls = this.renderer.info.render.calls;

      if (this.onPostRender) {
        this.onPostRender(now);
      }
    };
    this._rafId = requestAnimationFrame(tick);
  }

  getPerfMetrics() {
    const count = this._ftCount;
    const presetLabel =
      this.presetName === 'High' || this.presetName === 'Quality'
        ? `${this.presetName} (needs stronger GPU)`
        : this.presetName;
    const vram = this.getGpuVramStats();
    const base = {
      preset: presetLabel,
      fps: 0,
      avgMs: 0,
      p95Ms: 0,
      p99Ms: 0,
      maxMs: 0,
      framesOver25MsCount: this.framesOver25MsCount,
      framesOver25MsTransitionCount: this.framesOver25MsTransitionCount,
      framesOver25MsRandomCount: this.framesOver25MsRandomCount,
      framesOver25MsEvents: this.framesOver25MsEvents,
      roomTransitionCount: this.roomTransitionCount,
      loadMs: Math.round(this.loadTimeMs),
      compileMs: Math.round(this.compileTimeMs),
      triangles: this.lastTriangles || 0,
      calls: this.lastCalls || 0,
      visibleRooms: this.visibleRoomsCount,
      culledRooms: this.culledRoomsCount,
      totalRooms: this.rooms.size,
      instancedGroups: this.instancedGroupCount,
      vramMb: vram.vramMb,
      uniqueTextures: vram.uniqueTextures,
      rendererTextures: vram.rendererTextures,
      currentRoom: this.currentRoom,
      texCapPx: this.texCapPx || 1024,
      samples: count,
    };
    if (count === 0) return base;

    let sum = 0;
    const start = (this._ftHead - count + this.maxSamples) % this.maxSamples;
    for (let i = 0; i < count; i += 1) {
      const v = this._ftRing[(start + i) % this.maxSamples];
      this._ftSortScratch[i] = v;
      sum += v;
    }
    const sorted = this._ftSortScratch.subarray(0, count).sort();
    const avgMs = sum / count;
    return {
      ...base,
      fps: avgMs > 0 ? 1000 / avgMs : 0,
      avgMs,
      p95Ms: sorted[Math.min(count - 1, Math.floor(count * 0.95))],
      p99Ms: sorted[Math.min(count - 1, Math.floor(count * 0.99))],
      maxMs: sorted[count - 1],
      triangles: this.lastTriangles || this.renderer.info.render.triangles,
      calls: this.lastCalls || this.renderer.info.render.calls,
    };
  }
}

export { HouseSceneController as BedroomSceneController };
