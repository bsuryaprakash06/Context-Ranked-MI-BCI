import { MINIMAP_DOORWAYS, ROOM_CONFIGS, ROOM_DEVICES } from './houseLayout.js';

/**
 * Architectural 2D floor-plan mini-map renderer & click-to-walk operator navigator.
 * Uses an offscreen cached base layer and throttled dirty redraws (~11 Hz max) to avoid per-frame Canvas2D overhead.
 */
export class HouseMinimap {
  constructor(canvas, onWalkRequest) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onWalkRequest = onWalkRequest;

    // World XZ bounds spanning all 6 interior zones
    this.worldMinX = -9.6;
    this.worldMaxX = 5.7;
    this.worldMinZ = -11.8;
    this.worldMaxZ = 3.3;
    this.pad = 10;

    const usableW = this.canvas.width - this.pad * 2;
    const usableH = this.canvas.height - this.pad * 2;
    this._scale = Math.min(usableW / (this.worldMaxX - this.worldMinX), usableH / (this.worldMaxZ - this.worldMinZ));
    this._offsetX = this.pad + (usableW - (this.worldMaxX - this.worldMinX) * this._scale) * 0.5;
    this._offsetZ = this.pad + (usableH - (this.worldMaxZ - this.worldMinZ) * this._scale) * 0.5;

    this._roomLayouts = ROOM_CONFIGS.map((cfg) => {
      const tlx = this._offsetX + (cfg.bounds.minX - this.worldMinX) * this._scale;
      const tly = this._offsetZ + (cfg.bounds.minZ - this.worldMinZ) * this._scale;
      const brx = this._offsetX + (cfg.bounds.maxX - this.worldMinX) * this._scale;
      const bry = this._offsetZ + (cfg.bounds.maxZ - this.worldMinZ) * this._scale;
      return { cfg, x: tlx, y: tly, w: brx - tlx, h: bry - tly };
    });

    this._devicePoints = [];
    for (const [rKey, devs] of Object.entries(ROOM_DEVICES)) {
      for (const dev of devs) {
        this._devicePoints.push({
          roomKey: rKey,
          id: dev.id,
          posX: dev.pos[0],
          posZ: dev.pos[1],
          cx: this._offsetX + (dev.pos[0] - this.worldMinX) * this._scale,
          cy: this._offsetZ + (dev.pos[1] - this.worldMinZ) * this._scale,
        });
      }
    }

    this._staticCanvas = null;
    this._lastStateKey = '';
    this._lastDrawMs = -Infinity;
    this.minIntervalMs = 100; // ~10 Hz ceiling
    this._doorRects = MINIMAP_DOORWAYS.map((dw) => {
      const tl = this.worldToCanvas(dw.minX, dw.minZ);
      const br = this.worldToCanvas(dw.maxX, dw.maxZ);
      return { x: tl.cx, y: tl.cy, w: Math.max(2, br.cx - tl.cx), h: Math.max(2, br.cy - tl.cy) };
    });

    this.canvas.addEventListener('click', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * this.canvas.width;
      const pz = ((e.clientY - rect.top) / rect.height) * this.canvas.height;
      const { x, z } = this.canvasToWorld(px, pz);
      if (this.onWalkRequest) this.onWalkRequest(x, z);
    });
  }

  _ensureStaticLayer() {
    if (this._staticCanvas) return this._staticCanvas;
    const off = document.createElement('canvas');
    off.width = this.canvas.width;
    off.height = this.canvas.height;
    const ctx = off.getContext('2d');
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, off.width, off.height);

    for (const { cfg, x, y, w, h } of this._roomLayouts) {
      ctx.fillStyle = cfg.hasDevices ? 'rgba(30, 41, 59, 0.92)' : 'rgba(51, 65, 85, 0.72)';
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = '#64748b';
      ctx.lineWidth = 1.0;
      ctx.strokeRect(x, y, w, h);

      ctx.fillStyle = '#94a3b8';
      ctx.font = 'bold 9.5px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(cfg.shortLabel, x + w * 0.5, y + h * 0.5 + 3);
    }

    ctx.fillStyle = '#38bdf8';
    for (const r of this._doorRects) {
      ctx.fillRect(r.x, r.y, r.w, r.h);
    }

    this._staticCanvas = off;
    return off;
  }

  worldToCanvas(wx, wz) {
    return {
      cx: this._offsetX + (wx - this.worldMinX) * this._scale,
      cy: this._offsetZ + (wz - this.worldMinZ) * this._scale,
      scale: this._scale,
      offsetX: this._offsetX,
      offsetZ: this._offsetZ,
    };
  }

  canvasToWorld(cx, cy) {
    return {
      x: this.worldMinX + (cx - this._offsetX) / this._scale,
      z: this.worldMinZ + (cy - this._offsetZ) / this._scale,
    };
  }

  drawIfNeeded(controller, nowMs = performance.now(), force = false) {
    const ctx = this.ctx;
    if (!ctx || !controller) return false;

    const selId = controller.selectedDevice ? `${controller.selectedDevice.roomKey}:${controller.selectedDevice.id}` : '';
    const nearId = controller.nearbyDevice ? `${controller.nearbyDevice.roomKey}:${controller.nearbyDevice.id}` : '';
    const qx = Math.round(controller.avatarPos.x * 50);
    const qz = Math.round(controller.avatarPos.z * 50);
    const qy = Math.round(controller.avatarYaw * 32);
    const stateKey = `${controller.currentRoom}|${qx}|${qz}|${qy}|${selId}|${nearId}`;

    if (!force) {
      if (stateKey === this._lastStateKey) return false;
      if (nowMs - this._lastDrawMs < this.minIntervalMs) return false;
    }

    this._lastStateKey = stateKey;
    this._lastDrawMs = nowMs;

    const staticLayer = this._ensureStaticLayer();
    ctx.drawImage(staticLayer, 0, 0);

    // Highlight active room only
    for (const { cfg, x, y, w, h } of this._roomLayouts) {
      if (cfg.key !== controller.currentRoom) continue;
      ctx.fillStyle = 'rgba(56, 189, 248, 0.24)';
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.8;
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = '#e0f2fe';
      ctx.font = 'bold 9.5px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(cfg.shortLabel, x + w * 0.5, y + h * 0.5 + 3);
      break;
    }

    // Re-tint open doorways cleanly on active border
    ctx.fillStyle = '#38bdf8';
    for (const r of this._doorRects) {
      ctx.fillRect(r.x, r.y, r.w, r.h);
    }

    // Dynamic device status dots
    for (const dp of this._devicePoints) {
      const isSel = controller.selectedDevice?.roomKey === dp.roomKey && controller.selectedDevice?.id === dp.id;
      const isNear =
        controller.currentRoom === dp.roomKey &&
        Math.hypot(controller.avatarPos.x - dp.posX, controller.avatarPos.z - dp.posZ) <= 2.75;
      ctx.beginPath();
      ctx.arc(dp.cx, dp.cy, isSel ? 4.2 : 2.7, 0, Math.PI * 2);
      ctx.fillStyle = isSel ? '#facc15' : isNear ? '#34d399' : '#64748b';
      ctx.fill();
    }

    // Avatar & Heading Triangle
    const avX = this._offsetX + (controller.avatarPos.x - this.worldMinX) * this._scale;
    const avZ = this._offsetZ + (controller.avatarPos.z - this.worldMinZ) * this._scale;
    ctx.save();
    ctx.translate(avX, avZ);
    ctx.rotate(-controller.avatarYaw + Math.PI * 0.5);
    ctx.beginPath();
    ctx.moveTo(6.5, 0);
    ctx.lineTo(-4.5, -4.0);
    ctx.lineTo(-4.5, 4.0);
    ctx.closePath();
    ctx.fillStyle = '#f97316';
    ctx.fill();
    ctx.strokeStyle = '#fff7ed';
    ctx.lineWidth = 1.0;
    ctx.stroke();
    ctx.restore();
    return true;
  }

  draw(controller) {
    return this.drawIfNeeded(controller, performance.now(), true);
  }
}
