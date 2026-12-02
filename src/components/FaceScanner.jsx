import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, Camera, RefreshCw, ScanFace } from 'lucide-react';
import {
  FACE_EMBEDDING_DIM,
  averageNormalizedEmbeddings,
  detectFacesWithDescriptors,
  loadFaceEngine,
} from '../lib/faceEngine.js';

const SCAN_FRAMES = 3;
const FRAME_DELAY_MS = 140;

export default function FaceScanner({
  indexedPhotos,
  onMatchComplete,
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  const [modelStage, setModelStage] = useState('LOADING MODELS');
  const [modelsReady, setModelsReady] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [scanError, setScanError] = useState('');
  const [scanning, setScanning] = useState(false);
  const [cameraAttempt, setCameraAttempt] = useState(0);

  const stopCameraTracks = useCallback(() => {
    const activeStream = streamRef.current;
    if (activeStream) {
      activeStream.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors during cleanup
        }
      });
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraReady(false);
  }, []);

  // Load & warm up ResNet-34 face recognition models once on mount
  useEffect(() => {
    let active = true;

    async function initEngine() {
      try {
        await loadFaceEngine((stage) => {
          if (active) setModelStage(stage);
        });
        if (!active) return;

        setModelsReady(true);
        setModelStage('MODELS READY');
      } catch (err) {
        if (!active) return;
        console.error('[FaceScanner] Model initialization failed:', err);
        setModelStage('MODEL ERROR');
        setScanError(
          'Could not load face recognition models. Check your internet connection and reload.'
        );
      }
    }

    initEngine();

    return () => {
      active = false;
    };
  }, []);

  // Request front camera and bind stream to <video>
  useEffect(() => {
    let active = true;

    async function startCamera() {
      setCameraError('');
      setCameraReady(false);

      if (
        typeof navigator === 'undefined' ||
        !navigator.mediaDevices ||
        typeof navigator.mediaDevices.getUserMedia !== 'function'
      ) {
        setCameraError(
          'Camera access is unavailable. Open this site over HTTPS (or localhost) in a modern browser.'
        );
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: 'user',
            width: { ideal: 720 },
            height: { ideal: 720 },
          },
          audio: false,
        });

        if (!active) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;
        const videoEl = videoRef.current;
        if (videoEl) {
          videoEl.srcObject = stream;
          // Play explicitly for mobile browsers that defer autoPlay
          videoEl.play().catch(() => {});
          if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
            setCameraReady(true);
          }
        }
      } catch (err) {
        if (!active) return;
        const name = err?.name || '';
        if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
          setCameraError(
            'Camera permission was denied. Allow camera access in your browser settings and tap Retry Camera.'
          );
        } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
          setCameraError('No front camera was detected on this device.');
        } else if (name === 'NotReadableError' || name === 'TrackStartError') {
          setCameraError(
            'Your camera is currently in use by another app. Close the other app and tap Retry Camera.'
          );
        } else {
          setCameraError(
            'Unable to access camera. Ensure camera permissions are enabled over HTTPS.'
          );
        }
      }
    }

    startCamera();

    return () => {
      active = false;
      stopCameraTracks();
    };
  }, [cameraAttempt, stopCameraTracks]);

  const handleVideoReady = () => {
    const videoEl = videoRef.current;
    if (videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      setCameraReady(true);
    }
  };

  async function handleScan() {
    if (!modelsReady || !cameraReady || scanning) {
      return;
    }

    const videoEl = videoRef.current;
    if (!videoEl || videoEl.readyState < 2 || videoEl.videoWidth === 0) {
      setScanError('Camera feed is not ready yet. Wait a moment and try again.');
      return;
    }

    setScanning(true);
    setScanError('');

    try {
      let canvas = canvasRef.current;
      if (!canvas) {
        canvas = document.createElement('canvas');
        canvasRef.current = canvas;
      }

      canvas.width = videoEl.videoWidth;
      canvas.height = videoEl.videoHeight;

      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) {
        throw new Error('Could not acquire 2D canvas context');
      }

      // Capture multiple frames spaced briefly apart and average their L2-normalized descriptors
      const collectedDescriptors = [];
      for (let frameIdx = 0; frameIdx < SCAN_FRAMES; frameIdx++) {
        // Draw unmirrored frame for accurate facial landmark geometry
        ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);

        const faces = await detectFacesWithDescriptors(canvas, {
          minConfidence: 0.5,
          maxResults: 5,
        });

        if (faces.length > 1) {
          setScanError('Multiple faces detected. Please make sure only you are in the frame.');
          setScanning(false);
          return;
        }

        if (faces.length === 1 && faces[0].descriptor?.length === FACE_EMBEDDING_DIM) {
          collectedDescriptors.push(faces[0].descriptor);
        }

        if (frameIdx < SCAN_FRAMES - 1) {
          await new Promise((resolve) => setTimeout(resolve, FRAME_DELAY_MS));
        }
      }

      if (collectedDescriptors.length === 0) {
        setScanError('No face detected. Face the light and center your face in the frame.');
        setScanning(false);
        return;
      }

      const embedding = averageNormalizedEmbeddings(collectedDescriptors);
      if (embedding.length !== FACE_EMBEDDING_DIM) {
        setScanError('Could not extract facial features. Move slightly closer and retry.');
        setScanning(false);
        return;
      }

      const response = await fetch('/api/match', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'match',
          embedding,
        }),
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        setScanError(data.error || 'Matching request failed. Please try again.');
        setScanning(false);
        return;
      }

      stopCameraTracks();
      onMatchComplete(
        Array.isArray(data.matches) ? data.matches : [],
        typeof data.totalIndexed === 'number' ? data.totalIndexed : indexedPhotos
      );
    } catch (err) {
      console.error('[FaceScanner] Scan failed:', err);
      setScanError('Scan failed. Keep still in clear lighting and try again.');
      setScanning(false);
    }
  }

  const isReadyToScan = modelsReady && cameraReady && !cameraError && !scanning;
  const statusLabel = cameraError
    ? 'CAMERA BLOCKED'
    : !modelsReady
      ? modelStage
      : !cameraReady
        ? 'STARTING CAMERA'
        : scanning
          ? 'ANALYZING FACE'
          : 'CAMERA READY';

  return (
    <div className="min-h-dvh w-full bg-[#09090B] text-[#FAFAFA] flex flex-col px-4 py-5 sm:px-6">
      <header className="max-w-lg w-full mx-auto flex items-center justify-between gap-3 border-b border-[#27272A] pb-4">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-2.5 h-2.5 rounded-xs bg-[#F59E0B] shrink-0" aria-hidden="true" />
          <div className="min-w-0">
            <h1 className="font-mono text-xs sm:text-sm uppercase tracking-[0.16em] text-[#FAFAFA] truncate">
              Nithin &amp; Soumya — Photo Finder
            </h1>
            <p className="text-xs text-[#A1A1AA] truncate">
              Scan your face to find your photos
            </p>
          </div>
        </div>
        <span className="font-mono text-[11px] uppercase tracking-wider text-[#A1A1AA] shrink-0">
          {indexedPhotos} {indexedPhotos === 1 ? 'PHOTO' : 'PHOTOS'}
        </span>
      </header>

      <main className="max-w-lg w-full mx-auto flex-1 flex flex-col justify-center py-6">
        <div className="bg-[#111113] border border-[#27272A] rounded p-4 sm:p-5">
          {/* Status bar */}
          <div className="flex items-center justify-between gap-2 mb-3">
            <span className="font-mono text-[11px] uppercase tracking-widest text-[#A1A1AA]">
              Live Biometric Check
            </span>
            <span
              className={`font-mono text-[11px] uppercase tracking-wider px-2 py-0.5 rounded-xs border ${
                isReadyToScan
                  ? 'border-[#F59E0B]/50 text-[#F59E0B] bg-[#18181B]'
                  : cameraError
                    ? 'border-red-500/40 text-red-300 bg-[#18181B]'
                    : 'border-[#27272A] text-[#A1A1AA] bg-[#18181B]'
              }`}
            >
              {statusLabel}
            </span>
          </div>

          {/* Camera viewport */}
          <div className="relative w-full aspect-[3/4] sm:aspect-square bg-[#09090B] border border-[#27272A] rounded-sm overflow-hidden">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              onLoadedMetadata={handleVideoReady}
              onCanPlay={handleVideoReady}
              style={{ transform: 'scaleX(-1)' }}
              className={`w-full h-full object-cover transition-opacity duration-300 ${
                cameraReady && !cameraError ? 'opacity-100' : 'opacity-0'
              }`}
            />

            {/* Minimalist framing reticle */}
            {!cameraError && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-8">
                <div className="relative w-56 h-72 sm:w-64 sm:h-80">
                  <div className="absolute top-0 left-0 w-7 h-7 border-t-2 border-l-2 border-[#F59E0B]" />
                  <div className="absolute top-0 right-0 w-7 h-7 border-t-2 border-r-2 border-[#F59E0B]" />
                  <div className="absolute bottom-0 left-0 w-7 h-7 border-b-2 border-l-2 border-[#F59E0B]" />
                  <div className="absolute bottom-0 right-0 w-7 h-7 border-b-2 border-r-2 border-[#F59E0B]" />
                  <div className="absolute inset-4 border border-dashed border-[#FAFAFA]/20 rounded-[45%]" />
                </div>
              </div>
            )}

            {/* Loading overlay while camera or models warm up */}
            {!cameraError && (!cameraReady || !modelsReady) && (
              <div className="absolute inset-0 bg-[#09090B]/80 flex flex-col items-center justify-center p-6 text-center">
                <Camera className="w-7 h-7 text-[#F59E0B] mb-3" />
                <p className="font-mono text-xs uppercase tracking-widest text-[#FAFAFA]">
                  {!modelsReady ? modelStage : 'CONNECTING CAMERA'}
                </p>
                <p className="text-xs text-[#A1A1AA] mt-2 max-w-xs">
                  First visit caches compact AI models locally in your browser.
                </p>
              </div>
            )}

            {/* Camera permission / hardware error state */}
            {cameraError && (
              <div className="absolute inset-0 bg-[#09090B] flex flex-col items-center justify-center p-6 text-center">
                <AlertTriangle className="w-8 h-8 text-[#F59E0B] mb-3" />
                <p className="text-sm font-medium text-[#FAFAFA] mb-2">Camera unavailable</p>
                <p className="text-xs text-[#A1A1AA] leading-relaxed max-w-xs mb-5">
                  {cameraError}
                </p>
                <button
                  type="button"
                  onClick={() => setCameraAttempt((n) => n + 1)}
                  className="min-h-[44px] px-4 bg-[#F59E0B] hover:bg-[#D97706] text-[#09090B] font-semibold text-xs uppercase tracking-wider font-mono rounded-sm flex items-center gap-2 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Retry Camera</span>
                </button>
              </div>
            )}
          </div>

          {scanError && (
            <div
              role="alert"
              className="mt-4 bg-[#18181B] border border-red-500/40 text-red-300 text-xs px-3.5 py-2.5 rounded-sm leading-relaxed"
            >
              {scanError}
            </div>
          )}

          <div className="mt-4 space-y-3">
            <button
              type="button"
              onClick={handleScan}
              disabled={!isReadyToScan}
              className="w-full min-h-[48px] bg-[#F59E0B] hover:bg-[#D97706] disabled:bg-[#27272A] disabled:text-[#71717A] text-[#09090B] font-semibold text-sm tracking-wide rounded-sm transition-colors flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed"
            >
              <ScanFace className="w-4 h-4" />
              <span>{scanning ? 'Scanning & Matching...' : 'Scan My Face'}</span>
            </button>

            <p className="text-xs text-[#A1A1AA] text-center leading-relaxed">
              Center your face in even light without sunglasses. Only numeric facial vectors leave
              this device.
            </p>
          </div>
        </div>
      </main>
    </div>
  );
}
