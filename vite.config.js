import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { handleMatchRequest } from './lib/matcher.js';

const LOCAL_IMAGE_EXT_REGEX = /\.(jpe?g|png|webp|gif|bmp|avif|tiff?|heic|heif)$/i;
const MIME_BY_EXT = {
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.avif': 'image/avif',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.heic': 'image/heic',
  '.heif': 'image/heif',
};

const MAX_BODY_BYTES = 2 * 1024 * 1024;
const EMPTY_META = { dim: 128, photos: [] };

function readFaceIndexFromDisk() {
  const dataDir = path.resolve(process.cwd(), 'data');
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
    console.error('[vite-dev /api/match] Failed to read binary face index:', err);
    meta = EMPTY_META;
    embeddings = new Int8Array(0);
  }

  return { meta, embeddings };
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let totalBytes = 0;

    req.on('data', (chunk) => {
      totalBytes += chunk.length;
      if (totalBytes > MAX_BODY_BYTES) {
        reject(new Error('PAYLOAD_TOO_LARGE'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });

    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8').trim();
      if (!raw) {
        resolve(null);
        return;
      }
      try {
        resolve(JSON.parse(raw));
      } catch {
        reject(new Error('INVALID_JSON'));
      }
    });

    req.on('error', (err) => reject(err));
  });
}

function matchApiDevPlugin(env) {
  return {
    name: 'local-api-match-middleware',
    configureServer(server) {
      server.middlewares.use('/api/match', async (req, res, next) => {
        const reqPath = (req.url || '').split('?')[0];
        if (reqPath !== '' && reqPath !== '/') {
          return next();
        }

        const sendJson = (status, payload) => {
          res.statusCode = status;
          res.setHeader('Content-Type', 'application/json');
          res.setHeader('Cache-Control', 'no-store');
          res.end(JSON.stringify(payload));
        };

        if (req.method !== 'POST') {
          const { status, payload } = handleMatchRequest({
            method: req.method,
            body: null,
            meta: EMPTY_META,
            embeddings: new Int8Array(0),
            threshold: Number(env.MATCH_THRESHOLD || process.env.MATCH_THRESHOLD) || 0.95,
          });
          return sendJson(status, payload);
        }

        let body;
        try {
          body = await readJsonBody(req);
        } catch (err) {
          if (err.message === 'PAYLOAD_TOO_LARGE') {
            return sendJson(413, { error: 'Request payload too large' });
          }
          return sendJson(400, { error: 'Malformed JSON body' });
        }

        const threshold = Number(env.MATCH_THRESHOLD || process.env.MATCH_THRESHOLD) || 0.95;
        const { meta, embeddings } = readFaceIndexFromDisk();

        const { status, payload } = handleMatchRequest({
          method: req.method,
          body,
          meta,
          embeddings,
          threshold,
        });

        return sendJson(status, payload);
      });
    },
  };
}

function isLocalhostRequest(req) {
  if (req.headers['x-forwarded-for']) {
    return false;
  }
  const host = String(req.headers.host || '').toLowerCase();
  if (!/^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host)) {
    return false;
  }
  const remoteAddr = req.socket?.remoteAddress || '';
  return (
    remoteAddr === '127.0.0.1' ||
    remoteAddr === '::1' ||
    remoteAddr === '::ffff:127.0.0.1'
  );
}

function scanLocalImagesRecursive(rootDir) {
  const results = [];
  const queue = [{ absDir: rootDir, prefix: '' }];

  while (queue.length > 0) {
    const { absDir, prefix } = queue.shift();
    let entries;
    try {
      entries = fs.readdirSync(absDir, { withFileTypes: true });
    } catch {
      continue;
    }

    for (const entry of entries) {
      const fullPath = path.join(absDir, entry.name);
      const relPath = prefix ? `${prefix}/${entry.name}` : entry.name;

      let isDir = entry.isDirectory();
      let isFile = entry.isFile();
      if (entry.isSymbolicLink()) {
        try {
          const st = fs.statSync(fullPath);
          isDir = st.isDirectory();
          isFile = st.isFile();
        } catch {
          continue;
        }
      }

      if (isDir) {
        queue.push({ absDir: fullPath, prefix: relPath });
      } else if (isFile && LOCAL_IMAGE_EXT_REGEX.test(entry.name)) {
        results.push({ name: entry.name, relPath });
      }
    }
  }

  results.sort((a, b) => a.relPath.localeCompare(b.relPath));
  return results;
}

function localFolderDevPlugin() {
  let activeRootDir = null;

  return {
    name: 'local-folder-dev-middleware',
    configureServer(server) {
      server.middlewares.use('/__dev-local-index', async (req, res) => {
        const sendJson = (status, payload) => {
          res.statusCode = status;
          res.setHeader('Content-Type', 'application/json');
          res.setHeader('Cache-Control', 'no-store');
          res.end(JSON.stringify(payload));
        };

        if (!isLocalhostRequest(req)) {
          return sendJson(403, { error: 'Restricted to localhost' });
        }

        const parsedUrl = new URL(req.url || '/', 'http://localhost');
        const reqPath = parsedUrl.pathname;

        if (req.method === 'POST' && reqPath === '/scan') {
          let body;
          try {
            body = await readJsonBody(req);
          } catch (err) {
            if (err.message === 'PAYLOAD_TOO_LARGE') {
              return sendJson(413, { error: 'Request payload too large' });
            }
            return sendJson(400, { error: 'Malformed JSON body' });
          }

          const rawPath = typeof body?.dirPath === 'string' ? body.dirPath.trim() : '';
          if (!rawPath) {
            return sendJson(400, { error: 'Please enter a local folder path' });
          }

          const expandedPath =
            rawPath === '~'
              ? os.homedir()
              : rawPath.startsWith('~/')
                ? path.join(os.homedir(), rawPath.slice(2))
                : rawPath;
          const resolvedDir = path.resolve(expandedPath);

          try {
            if (!fs.existsSync(resolvedDir) || !fs.statSync(resolvedDir).isDirectory()) {
              return sendJson(400, { error: 'Folder not found or not a directory' });
            }
          } catch {
            return sendJson(400, { error: 'Could not access folder path' });
          }

          const files = scanLocalImagesRecursive(resolvedDir);
          activeRootDir = resolvedDir;

          return sendJson(200, {
            ok: true,
            dirPath: resolvedDir,
            folderName: path.basename(resolvedDir),
            files,
          });
        }

        if (req.method === 'GET' && reqPath === '/file') {
          if (!activeRootDir) {
            return sendJson(400, { error: 'No local folder scanned yet' });
          }

          const rel = parsedUrl.searchParams.get('rel') || '';
          if (!rel) {
            return sendJson(400, { error: 'Missing rel query parameter' });
          }

          const targetPath = path.resolve(activeRootDir, rel);
          const rootPrefix = activeRootDir.endsWith(path.sep)
            ? activeRootDir
            : activeRootDir + path.sep;
          if (!targetPath.startsWith(rootPrefix) || !LOCAL_IMAGE_EXT_REGEX.test(targetPath)) {
            return sendJson(403, { error: 'Forbidden path' });
          }

          try {
            if (!fs.existsSync(targetPath) || !fs.statSync(targetPath).isFile()) {
              return sendJson(404, { error: 'File not found' });
            }
          } catch {
            return sendJson(404, { error: 'File not found' });
          }

          const ext = path.extname(targetPath).toLowerCase();
          res.statusCode = 200;
          res.setHeader('Content-Type', MIME_BY_EXT[ext] || 'application/octet-stream');
          res.setHeader('Cache-Control', 'no-store');

          const stream = fs.createReadStream(targetPath);
          stream.on('error', () => {
            if (!res.headersSent) {
              sendJson(500, { error: 'Failed to read file' });
            } else {
              res.end();
            }
          });
          stream.pipe(res);
          return;
        }

        return sendJson(404, { error: 'Not found' });
      });
    },
  };
}

const ALLOWED_NGROK_HOSTS = [
  '.ngrok-free.dev',
  '.ngrok-free.app',
  '.ngrok.io',
  '.ngrok.app',
];

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');

  return {
    plugins: [react(), tailwindcss(), matchApiDevPlugin(env), localFolderDevPlugin()],
    server: {
      allowedHosts: ALLOWED_NGROK_HOSTS,
    },
    preview: {
      allowedHosts: ALLOWED_NGROK_HOSTS,
    },
  };
});
