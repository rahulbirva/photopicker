# Face-Scan Photo Finder

A zero-cost, privacy-first event photo finder built with **Vite + React + Tailwind CSS**, **Google Drive** for free photo hosting, **Vercel Serverless Functions** for fast Int8 binary vector matching, and **`@vladmandic/human`** for on-device face detection.

Designed to scale cleanly to **5,000–15,000+ photos** (~1 KB per 1024-D face in Int8 binary format, well under GitHub's 100 MB limit and sub-50ms server matching).

## Architecture & Privacy

- **Direct Access:** Visitors open the app and immediately scan their face live using their device camera to unlock photos they appear in.
- **No selfie images leave the visitor's device:** Face detection, anti-spoof checks, and 1024-D embedding extraction run strictly in the browser via WebGL. Only `{ action, embedding }` is sent to `POST /api/match`.
- **Private Int8 binary index:** Photo Drive IDs and face counts live in `data/meta.json`, and quantized Int8 face vectors live in `data/faces.bin`. Neither file is placed in `public/` or bundled into client JavaScript. Visitors only receive Google Drive IDs for photos that match their scan.
- **Dev-only indexer:** `/admin-index` is only active when `import.meta.env.DEV === true`. Production builds strip the indexer and redirect `/admin-index` immediately to `/`.

---

## 1. Local Setup

```bash
npm install
cp .env.example .env
```

Edit `.env` to configure your matching threshold:

```env
MATCH_THRESHOLD=0.55
```

Start the local dev server:

```bash
npm run dev
```

---

## 2. Export Google Drive Image IDs (Drive API v3)

1. Upload your event photos to a Google Drive folder (nested subfolders are supported).
2. Share that Google Drive folder with **"Anyone with the link" -> "Viewer"** so matched guests can view thumbnails and download originals without logging in.
3. Open [Google Apps Script](https://script.google.com/), create a new project, and paste `scripts/export_drive_ids.gs`.
4. In the Apps Script editor left sidebar, click **Services (`+`) -> Drive API -> Version `v3` -> Add**.
5. Copy the folder ID from your Drive folder URL (`https://drive.google.com/drive/folders/<FOLDER_ID>`) and paste it into `FOLDER_ID` at the top of the script.
6. Run `exportDriveImageIds()` and approve Drive permissions.
7. Download `drive_files.json` from the root of your **My Drive**.

---

## 3. Index Photos (With Checkpoint/Resume) & Calibrate (`/admin-index`)

With `npm run dev` running, open `http://localhost:5173/admin-index` in a desktop browser:

1. **Tab A — Batch Photo Indexer:**
   - **Step 1:** Upload `drive_files.json`.
   - **Optional Checkpoint Resume:** If continuing a large run, load your previous `meta.json` + `faces.bin` pair to skip already-indexed Drive IDs automatically.
   - **Step 2:** Select the matching local folder containing your event photos. Unsupported/unreadable files (e.g., `.heic` on Windows browsers) are logged and skipped gracefully.
   - **Step 3:** Click **Start Indexing**. Images are EXIF-corrected, resized to max 1600px, processed sequentially, and quantized in memory to `Int8Array` chunks.
   - At any pause point or upon completion, click **Download Both (Checkpoint)** and save `meta.json` and `faces.bin` to `data/meta.json` and `data/faces.bin`.
2. **Tab B — Threshold Calibrator:**
   - Uses Tab A's in-memory index automatically, or loads `data/meta.json` + `data/faces.bin`.
   - Upload a test selfie or snap one from your webcam.
   - Slide `MATCH_THRESHOLD` (`0.40`–`0.75`) while inspecting matched thumbnails and the top 5 "just missed" photos.
   - Copy your chosen sweet-spot threshold into `.env` (`MATCH_THRESHOLD`) and Vercel.

---

## 4. Deploy to Vercel

1. Commit your updated `data/meta.json` and `data/faces.bin` (or deploy via Vercel CLI directly from your workspace).
2. Import the repository into [Vercel](https://vercel.com/) (framework preset: **Vite**). `vercel.json` automatically bundles `data/{meta.json,faces.bin}` into `api/match.js` and configures SPA rewrites.
3. In **Vercel Project Settings -> Environment Variables**, configure:
   - `MATCH_THRESHOLD` — your calibrated cosine similarity threshold (default: `0.55`)
4. Deploy! Visitors open your Vercel URL over HTTPS, scan their face live, and immediately browse and download their matched photos.
