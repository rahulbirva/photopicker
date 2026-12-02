import fs from 'node:fs';
import path from 'node:path';
import { handleMatchRequest } from '../lib/matcher.js';

const EMPTY_META = { dim: 1024, photos: [] };
let cachedIndex = null;

function loadFaceIndex() {
  if (cachedIndex !== null) {
    return cachedIndex;
  }

  const dataDir = path.join(process.cwd(), 'data');
  const metaPath = path.join(dataDir, 'meta.json');
  const binPath = path.join(dataDir, 'faces.bin');

  let meta = EMPTY_META;
  let embeddings = new Int8Array(0);

  try {
    if (fs.existsSync(metaPath)) {
      const rawMeta = fs.readFileSync(metaPath, 'utf8').trim();
      if (rawMeta) {
        const parsed = JSON.parse(rawMeta);
        if (parsed && typeof parsed.dim === 'number' && Array.isArray(parsed.photos)) {
          meta = parsed;
        }
      }
    }

    if (fs.existsSync(binPath)) {
      const buf = fs.readFileSync(binPath);
      embeddings = new Int8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
  } catch (err) {
    console.error('[api/match] Failed to load binary face index:', err);
    meta = EMPTY_META;
    embeddings = new Int8Array(0);
  }

  cachedIndex = { meta, embeddings };
  return cachedIndex;
}

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');

  let parsedBody = req.body;
  if (typeof parsedBody === 'string') {
    try {
      parsedBody = parsedBody.trim() ? JSON.parse(parsedBody) : null;
    } catch {
      return res.status(400).json({ error: 'Malformed JSON body' });
    }
  }

  const matchThreshold = Number(process.env.MATCH_THRESHOLD) || 0.55;
  const { meta, embeddings } = loadFaceIndex();

  const { status, payload } = handleMatchRequest({
    method: req.method,
    body: parsedBody,
    meta,
    embeddings,
    threshold: matchThreshold,
  });

  return res.status(status).json(payload);
}
