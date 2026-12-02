/**
 * Pure isomorphic face embedding quantization, matching & request validation utilities.
 * Used by Vercel Serverless Functions (api/match.js), Vite dev middleware,
 * and the dev-only local Indexer & Threshold Calibrator in the browser.
 */

/**
 * Compute exact cosine similarity between two equal-length numeric vectors.
 * Guards against empty, mismatched, or zero-norm vectors.
 *
 * @param {number[] | Float32Array | Int8Array} a
 * @param {number[] | Float32Array | Int8Array} b
 * @returns {number}
 */
export function cosineSimilarity(a, b) {
  if (!a || !b || typeof a.length !== 'number' || typeof b.length !== 'number') {
    return 0;
  }
  const len = a.length;
  if (len === 0 || len !== b.length) {
    return 0;
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < len; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }

  if (normA === 0 || normB === 0) {
    return 0;
  }

  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * Validate that an incoming embedding is an array of finite numbers with length >= 128.
 *
 * @param {unknown} embedding
 * @returns {boolean}
 */
export function isValidEmbedding(embedding) {
  if (!Array.isArray(embedding) || embedding.length < 128) {
    return false;
  }
  for (let i = 0; i < embedding.length; i++) {
    const val = embedding[i];
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      return false;
    }
  }
  return true;
}

/**
 * Direction-preserving symmetric Int8 quantization for a single face embedding.
 * Maps [-maxAbs, +maxAbs] -> [-127, +127]. Because cosine similarity is invariant
 * to positive scalar multiplication, the scale factor does not need to be stored.
 *
 * @param {ArrayLike<number>} vector
 * @returns {Int8Array | null}
 */
export function quantizeEmbedding(vector) {
  if (!vector || typeof vector.length !== 'number' || vector.length === 0) {
    return null;
  }

  const len = vector.length;
  let maxAbs = 0;

  for (let i = 0; i < len; i++) {
    const v = vector[i];
    if (!Number.isFinite(v)) {
      return null;
    }
    const abs = v < 0 ? -v : v;
    if (abs > maxAbs) {
      maxAbs = abs;
    }
  }

  if (maxAbs === 0) {
    return null;
  }

  const scale = 127 / maxAbs;
  const out = new Int8Array(len);

  for (let i = 0; i < len; i++) {
    const q = Math.round(vector[i] * scale);
    out[i] = q > 127 ? 127 : q < -127 ? -127 : q;
  }

  return out;
}

/**
 * Concatenate an array of Int8Array chunks into a single contiguous Int8Array.
 *
 * @param {Int8Array[]} chunks
 * @returns {Int8Array}
 */
export function concatInt8Chunks(chunks) {
  if (!Array.isArray(chunks) || chunks.length === 0) {
    return new Int8Array(0);
  }
  if (chunks.length === 1) {
    return chunks[0];
  }

  let totalLength = 0;
  for (let i = 0; i < chunks.length; i++) {
    totalLength += chunks[i].length;
  }

  const combined = new Int8Array(totalLength);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    combined.set(chunks[i], offset);
    offset += chunks[i].length;
  }
  return combined;
}

/**
 * Zero-allocation scan across binary Int8 embeddings returning either all scored
 * photos or only those meeting `minThreshold`, sorted descending by rawScore.
 */
function scanBinaryIndex(meta, int8Buffer, queryEmbedding, minThreshold) {
  if (
    !meta ||
    typeof meta.dim !== 'number' ||
    meta.dim <= 0 ||
    !Array.isArray(meta.photos) ||
    !int8Buffer ||
    typeof int8Buffer.length !== 'number' ||
    !queryEmbedding ||
    queryEmbedding.length !== meta.dim
  ) {
    return [];
  }

  const dim = meta.dim;
  const photos = meta.photos;
  const bufLen = int8Buffer.length;

  // Precompute query norm once before scanning all faces
  let normA = 0;
  for (let k = 0; k < dim; k++) {
    const qa = queryEmbedding[k];
    normA += qa * qa;
  }
  if (normA === 0) {
    return [];
  }
  const sqrtNormA = Math.sqrt(normA);

  const hasThreshold = typeof minThreshold === 'number';
  const results = [];
  let offset = 0;

  for (let i = 0; i < photos.length; i++) {
    const photo = photos[i];
    const faceCount = photo && typeof photo.n === 'number' && photo.n > 0 ? photo.n : 0;

    if (!photo || typeof photo.id !== 'string' || faceCount === 0) {
      offset += faceCount * dim;
      continue;
    }

    let bestScore = -Infinity;
    let hasComparableFace = false;

    for (let f = 0; f < faceCount; f++) {
      if (offset + dim > bufLen) {
        offset = bufLen;
        break;
      }

      let dot = 0;
      let normB = 0;

      for (let k = 0; k < dim; k++) {
        const qa = queryEmbedding[k];
        const qb = int8Buffer[offset + k];
        dot += qa * qb;
        normB += qb * qb;
      }

      offset += dim;

      if (normB > 0) {
        hasComparableFace = true;
        const sim = dot / (sqrtNormA * Math.sqrt(normB));
        if (sim > bestScore) {
          bestScore = sim;
        }
      }
    }

    if (hasComparableFace && (!hasThreshold || bestScore >= minThreshold)) {
      results.push({
        id: photo.id,
        score: Number(bestScore.toFixed(3)),
        rawScore: bestScore,
      });
    }
  }

  results.sort((a, b) => b.rawScore - a.rawScore);
  return results;
}

/**
 * Score every photo in the binary Int8 index against a query embedding,
 * sorted descending by raw cosine similarity. Used by the local Threshold Calibrator.
 *
 * @param {{ dim: number, photos: Array<{ id: string, n: number }> }} meta
 * @param {Int8Array} int8Buffer
 * @param {ArrayLike<number>} queryEmbedding
 * @returns {Array<{ id: string, score: number, rawScore: number }>}
 */
export function scoreAllPhotosBinary(meta, int8Buffer, queryEmbedding) {
  return scanBinaryIndex(meta, int8Buffer, queryEmbedding, null);
}

/**
 * Return matched photo IDs and rounded scores above or equal to threshold
 * from the binary Int8 index, sorted descending by cosine similarity.
 *
 * @param {{ dim: number, photos: Array<{ id: string, n: number }> }} meta
 * @param {Int8Array} int8Buffer
 * @param {ArrayLike<number>} queryEmbedding
 * @param {number} [threshold=0.55]
 * @returns {Array<{ id: string, score: number }>}
 */
export function matchEmbeddingBinary(meta, int8Buffer, queryEmbedding, threshold = 0.55) {
  const effectiveThreshold = Number.isFinite(threshold) ? threshold : 0.55;
  const matched = scanBinaryIndex(meta, int8Buffer, queryEmbedding, effectiveThreshold);
  return matched.map((item) => ({ id: item.id, score: item.score }));
}

/**
 * Shared handler for POST /api/match across Vercel Serverless and Vite dev middleware.
 *
 * @param {object} params
 * @param {string} params.method
 * @param {unknown} params.body
 * @param {{ dim: number, photos: Array<{ id: string, n: number }> }} params.meta
 * @param {Int8Array} params.embeddings
 * @param {number} params.threshold
 * @returns {{ status: number, payload: object }}
 */
export function handleMatchRequest({ method, body, meta, embeddings, threshold }) {
  if (method !== 'POST') {
    return {
      status: 405,
      payload: { error: 'Method not allowed' },
    };
  }

  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return {
      status: 400,
      payload: { error: 'Invalid JSON request body' },
    };
  }

  const totalIndexed = Array.isArray(meta?.photos) ? meta.photos.length : 0;

  if (body.action === 'status' || body.action === 'verify-pin') {
    return {
      status: 200,
      payload: {
        ok: true,
        indexedPhotos: totalIndexed,
      },
    };
  }

  if (body.action === 'match') {
    if (!isValidEmbedding(body.embedding)) {
      return {
        status: 400,
        payload: {
          error: 'Invalid or missing face embedding (numeric array of length >= 128 required)',
        },
      };
    }

    const matches = matchEmbeddingBinary(meta, embeddings, body.embedding, threshold);
    return {
      status: 200,
      payload: {
        matches,
        totalIndexed,
      },
    };
  }

  return {
    status: 400,
    payload: { error: 'Unsupported action' },
  };
}
