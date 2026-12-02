/**
 * Shared @vladmandic/human configuration factory.
 * Model weights are fetched from jsDelivr CDN and cached in browser IndexedDB.
 *
 * @param {object} [options]
 * @param {boolean} [options.enableAntispoof=true]
 * @returns {import('@vladmandic/human').Config}
 */
export function getHumanConfig({ enableAntispoof = true } = {}) {
  return {
    backend: 'webgl',
    cacheModels: true,
    debug: false,
    modelBasePath: 'https://cdn.jsdelivr.net/npm/@vladmandic/human/models/',
    face: {
      enabled: true,
      detector: {
        enabled: true,
        maxDetected: 30,
        rotation: true,
        minConfidence: 0.5,
        return: false,
      },
      mesh: { enabled: true },
      description: { enabled: true },
      antispoof: { enabled: enableAntispoof },
      iris: { enabled: false },
      emotion: { enabled: false },
      liveness: { enabled: false },
    },
    body: { enabled: false },
    hand: { enabled: false },
    object: { enabled: false },
    gesture: { enabled: false },
    segmentation: { enabled: false },
  };
}
