import * as THREE from 'three';

/**
 * Quality presets for runtime WebGL rendering. Default is Balanced per hardware baseline.
 */
export const QUALITY_PRESETS = {
  High: {
    name: 'High',
    maxPixelRatio: 1.0,
    renderScale: 1.0,
    shadows: true,
    shadowMapSize: 1536,
    shadowType: THREE.PCFSoftShadowMap,
    antialias: false, // Handled by SMAAPass in EffectComposer
    postProcess: true,
    useBloom: true,
    bloomStrength: 0.14,
    bloomRadius: 0.25,
    bloomThreshold: 1.55,
    autoDisableBelowFps: 35,
  },
  Quality: {
    name: 'Quality',
    maxPixelRatio: 1.0,
    renderScale: 1.0,
    shadows: true,
    shadowMapSize: 512,
    shadowType: THREE.BasicShadowMap,
    antialias: false, // Handled by SMAAPass in EffectComposer (no bloom)
    postProcess: true,
    useBloom: false,
    bloomStrength: 0.0,
    bloomRadius: 0.0,
    bloomThreshold: 1.0,
    autoDisableBelowFps: 35,
  },
  Balanced: {
    name: 'Balanced',
    maxPixelRatio: 1.0,
    renderScale: 0.75,
    shadows: true,
    shadowMapSize: 512,
    shadowType: THREE.BasicShadowMap,
    antialias: true,
    postProcess: false,
    useBloom: false,
    bloomStrength: 0.0,
    bloomRadius: 0.0,
    bloomThreshold: 1.0,
    autoDisableBelowFps: 35,
  },
  Low: {
    name: 'Low',
    maxPixelRatio: 1.0,
    renderScale: 1.0,
    shadows: false,
    shadowMapSize: 512,
    shadowType: THREE.BasicShadowMap,
    antialias: false,
    postProcess: false,
    useBloom: false,
    bloomStrength: 0.0,
    bloomRadius: 0.0,
    bloomThreshold: 1.0,
  },
};

export function resolveInitialPreset() {
  const params = new URLSearchParams(window.location.search);
  const q = (params.get('preset') || '').trim().toLowerCase();
  if (q === 'high') return 'High';
  if (q === 'quality') return 'Quality';
  if (q === 'balanced') return 'Balanced';
  if (q === 'low') return 'Low';
  return 'Balanced';
}
