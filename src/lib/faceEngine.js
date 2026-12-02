import * as faceapi from '@vladmandic/face-api';

export const FACE_EMBEDDING_DIM = 128;
export const MODEL_BASE_URL =
  'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/model/';

let engineLoaded = false;
let loadPromise = null;

/**
 * Load SSD MobileNet v1, 68-point facial landmarks, and ResNet-34 recognition models
 * once per session and warm up WebGL shaders.
 *
 * @param {(stage: string) => void} [onStage]
 * @returns {Promise<typeof faceapi>}
 */
export async function loadFaceEngine(onStage) {
  if (engineLoaded) {
    onStage?.('READY');
    return faceapi;
  }

  if (!loadPromise) {
    loadPromise = (async () => {
      onStage?.('LOADING MODELS');

      try {
        await faceapi.tf.setBackend('webgl');
      } catch {
        await faceapi.tf.setBackend('cpu');
      }
      await faceapi.tf.ready();

      await Promise.all([
        faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_BASE_URL),
        faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_BASE_URL),
        faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_BASE_URL),
      ]);

      onStage?.('WARMING UP WEBGL');
      try {
        if (typeof document !== 'undefined') {
          const warmupCanvas = document.createElement('canvas');
          warmupCanvas.width = 64;
          warmupCanvas.height = 64;
          await faceapi.detectAllFaces(
            warmupCanvas,
            new faceapi.SsdMobilenetv1Options({ minConfidence: 0.9, maxResults: 1 })
          );
        }
      } catch {
        // Warmup failure is non-fatal; real inference will still run
      }

      engineLoaded = true;
      onStage?.('READY');
      return faceapi;
    })().catch((err) => {
      loadPromise = null;
      throw err;
    });
  } else {
    onStage?.('LOADING MODELS');
  }

  return loadPromise;
}

/**
 * Detect faces, align via 68-point landmarks, and compute 128-D ResNet-34 descriptors.
 *
 * @param {HTMLCanvasElement | HTMLVideoElement | HTMLImageElement} input
 * @param {{ minConfidence?: number, maxResults?: number }} [options]
 */
export async function detectFacesWithDescriptors(
  input,
  { minConfidence = 0.35, maxResults = 50 } = {}
) {
  const api = await loadFaceEngine();
  const options = new api.SsdMobilenetv1Options({ minConfidence, maxResults });
  return api
    .detectAllFaces(input, options)
    .withFaceLandmarks()
    .withFaceDescriptors();
}

/**
 * L2-normalize each 128-D descriptor and average them elementwise to reduce
 * live mobile camera blur and frame-to-frame noise.
 *
 * @param {Array<ArrayLike<number>>} vectors
 * @returns {number[]}
 */
export function averageNormalizedEmbeddings(vectors) {
  if (!Array.isArray(vectors) || vectors.length === 0) {
    return [];
  }

  const sum = new Float64Array(FACE_EMBEDDING_DIM);
  let validCount = 0;

  for (let v = 0; v < vectors.length; v++) {
    const vec = vectors[v];
    if (!vec || vec.length !== FACE_EMBEDDING_DIM) continue;

    let normSq = 0;
    for (let i = 0; i < FACE_EMBEDDING_DIM; i++) {
      normSq += vec[i] * vec[i];
    }
    if (normSq === 0) continue;

    const invNorm = 1 / Math.sqrt(normSq);
    for (let i = 0; i < FACE_EMBEDDING_DIM; i++) {
      sum[i] += vec[i] * invNorm;
    }
    validCount += 1;
  }

  if (validCount === 0) {
    return [];
  }

  const out = new Array(FACE_EMBEDDING_DIM);
  for (let i = 0; i < FACE_EMBEDDING_DIM; i++) {
    out[i] = sum[i] / validCount;
  }
  return out;
}
