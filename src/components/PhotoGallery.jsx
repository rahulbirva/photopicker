import { useEffect, useRef, useState } from 'react';
import {
  Check,
  CheckSquare,
  Download,
  ExternalLink,
  ImageOff,
  RefreshCw,
  ScanFace,
  Square,
  X,
} from 'lucide-react';
import Lightbox from './Lightbox.jsx';

const BATCH_SIZE = 24;
const DOWNLOAD_STAGGER_MS = 800;
const IFRAME_CLEANUP_MS = 60000;

function getDriveDownloadUrl(id) {
  return `https://drive.google.com/uc?export=download&id=${encodeURIComponent(id)}`;
}

function PhotoCard({
  match,
  index,
  selectMode,
  isSelected,
  onToggleSelect,
  onOpen,
}) {
  const [retrySeed, setRetrySeed] = useState(0);
  const [failed, setFailed] = useState(false);

  const thumbUrl = `https://drive.google.com/thumbnail?id=${encodeURIComponent(
    match.id
  )}&sz=w1000${retrySeed > 0 ? `&retry=${retrySeed}` : ''}`;
  const downloadUrl = getDriveDownloadUrl(match.id);
  const driveViewUrl = `https://drive.google.com/file/d/${encodeURIComponent(match.id)}/view`;

  return (
    <article
      className={`group relative bg-[#111113] rounded-sm overflow-hidden border transition-colors ${
        selectMode && isSelected
          ? 'border-[#F59E0B] ring-1 ring-[#F59E0B]'
          : 'border-[#27272A]'
      }`}
    >
      <div className="aspect-[4/5] bg-[#18181B] relative overflow-hidden">
        {failed ? (
          <div
            onClick={selectMode ? () => onToggleSelect(match.id) : undefined}
            className={`w-full h-full flex flex-col items-center justify-center p-4 text-center ${
              selectMode ? 'cursor-pointer' : ''
            }`}
          >
            <ImageOff className="w-6 h-6 text-[#A1A1AA] mb-2" />
            <p className="text-xs text-[#A1A1AA] mb-3">Preview unavailable</p>
            {!selectMode && (
              <div className="flex flex-wrap items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setFailed(false);
                    setRetrySeed((s) => s + 1);
                  }}
                  className="min-h-[44px] px-3 bg-[#18181B] hover:bg-[#27272A] border border-[#27272A] rounded-sm font-mono text-[11px] uppercase text-[#FAFAFA] flex items-center gap-1.5 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Retry</span>
                </button>
                <a
                  href={driveViewUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="min-h-[44px] px-3 bg-[#18181B] hover:bg-[#27272A] border border-[#27272A] rounded-sm font-mono text-[11px] uppercase text-[#F59E0B] flex items-center gap-1.5"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  <span>Open</span>
                </a>
              </div>
            )}
          </div>
        ) : (
          <button
            type="button"
            onClick={() => (selectMode ? onToggleSelect(match.id) : onOpen(index))}
            aria-pressed={selectMode ? isSelected : undefined}
            aria-label={
              selectMode
                ? `${isSelected ? 'Deselect' : 'Select'} photo ${index + 1}`
                : `Open photo ${index + 1}`
            }
            className="w-full h-full block text-left cursor-pointer"
          >
            <img
              src={thumbUrl}
              alt={`Matched event photo ${index + 1}`}
              referrerPolicy="no-referrer"
              loading="lazy"
              onError={() => setFailed(true)}
              className={`w-full h-full object-cover transition-transform duration-300 ${
                selectMode ? '' : 'group-hover:scale-[1.02]'
              }`}
            />
          </button>
        )}

        {/* Selection checkbox in select mode */}
        {selectMode && (
          <span
            aria-hidden="true"
            className={`pointer-events-none absolute top-2 right-2 w-7 h-7 rounded-sm border flex items-center justify-center transition-colors ${
              isSelected
                ? 'bg-[#F59E0B] border-[#F59E0B] text-[#09090B]'
                : 'bg-[#09090B]/85 border-[#FAFAFA]/40 text-transparent'
            }`}
          >
            <Check className="w-4 h-4 stroke-[2.5]" />
          </span>
        )}

        {/* Quick download button (normal mode only) */}
        {!selectMode && (
          <a
            href={downloadUrl}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={`Download original photo ${index + 1}`}
            onClick={(e) => e.stopPropagation()}
            className="absolute bottom-2 right-2 min-h-[44px] min-w-[44px] bg-[#09090B]/90 hover:bg-[#F59E0B] text-[#FAFAFA] hover:text-[#09090B] border border-[#27272A] rounded-sm flex items-center justify-center transition-colors"
          >
            <Download className="w-4 h-4" />
          </a>
        )}
      </div>
    </article>
  );
}

export default function PhotoGallery({ matches, totalIndexed, onScanAgain }) {
  const [visibleCount, setVisibleCount] = useState(BATCH_SIZE);
  const [lightboxIndex, setLightboxIndex] = useState(null);
  const [selectMode, setSelectMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState(() => new Set());
  const [batchDownloading, setBatchDownloading] = useState(false);
  const [batchProgress, setBatchProgress] = useState({ current: 0, total: 0 });

  const batchCancelRef = useRef(false);
  const activeIframesRef = useRef([]);
  const cleanupTimersRef = useRef([]);

  useEffect(() => {
    const iframesRef = activeIframesRef;
    const timersRef = cleanupTimersRef;
    return () => {
      batchCancelRef.current = true;
      timersRef.current.forEach((timerId) => clearTimeout(timerId));
      timersRef.current = [];
      iframesRef.current.forEach((iframe) => {
        if (iframe.parentNode) {
          iframe.parentNode.removeChild(iframe);
        }
      });
      iframesRef.current = [];
    };
  }, []);

  const visibleMatches = matches.slice(0, visibleCount);
  const remaining = Math.max(0, matches.length - visibleCount);
  const allSelected = matches.length > 0 && selectedIds.size === matches.length;

  function toggleSelectMode() {
    if (batchDownloading) {
      batchCancelRef.current = true;
    }
    setSelectMode((prev) => {
      if (prev) {
        setSelectedIds(new Set());
      }
      return !prev;
    });
  }

  function handleToggleSelect(id) {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  }

  function handleSelectAll() {
    setSelectedIds(new Set(matches.map((m) => m.id)));
  }

  function handleClearSelection() {
    setSelectedIds(new Set());
  }

  function triggerSingleAnchorDownload(id) {
    const link = document.createElement('a');
    link.href = getDriveDownloadUrl(id);
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  function triggerIframeDownload(id) {
    const iframe = document.createElement('iframe');
    iframe.style.display = 'none';
    iframe.referrerPolicy = 'no-referrer';
    iframe.src = getDriveDownloadUrl(id);
    document.body.appendChild(iframe);
    activeIframesRef.current.push(iframe);

    const timerId = setTimeout(() => {
      if (iframe.parentNode) {
        iframe.parentNode.removeChild(iframe);
      }
      activeIframesRef.current = activeIframesRef.current.filter((el) => el !== iframe);
      cleanupTimersRef.current = cleanupTimersRef.current.filter((t) => t !== timerId);
    }, IFRAME_CLEANUP_MS);
    cleanupTimersRef.current.push(timerId);
  }

  async function handleDownloadSelected() {
    const idsToDownload = matches.filter((m) => selectedIds.has(m.id)).map((m) => m.id);
    if (idsToDownload.length === 0 || batchDownloading) return;

    if (idsToDownload.length === 1) {
      triggerSingleAnchorDownload(idsToDownload[0]);
      return;
    }

    batchCancelRef.current = false;
    setBatchDownloading(true);
    setBatchProgress({ current: 0, total: idsToDownload.length });

    for (let i = 0; i < idsToDownload.length; i++) {
      if (batchCancelRef.current) break;
      setBatchProgress({ current: i + 1, total: idsToDownload.length });
      triggerIframeDownload(idsToDownload[i]);

      if (i < idsToDownload.length - 1) {
        await new Promise((resolve) => setTimeout(resolve, DOWNLOAD_STAGGER_MS));
      }
    }

    setBatchDownloading(false);
  }

  return (
    <div className="min-h-dvh w-full bg-[#09090B] text-[#FAFAFA] flex flex-col">
      {/* Sticky header */}
      <header className="sticky top-0 z-30 bg-[#09090B] border-b border-[#27272A] px-4 py-3 sm:px-6">
        <div className="max-w-6xl mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-2.5 h-2.5 rounded-xs bg-[#F59E0B] shrink-0" aria-hidden="true" />
            <div className="min-w-0">
              <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#A1A1AA] truncate">
                Nithin &amp; Soumya — Photo Finder
              </p>
              <h1 className="font-mono text-xs sm:text-sm uppercase tracking-[0.14em] text-[#FAFAFA]">
                {matches.length} {matches.length === 1 ? 'PHOTO FOUND' : 'PHOTOS FOUND'}
                <span className="text-[#71717A]"> // {totalIndexed} INDEXED</span>
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {matches.length > 0 && (
              <button
                type="button"
                onClick={toggleSelectMode}
                disabled={batchDownloading}
                className={`min-h-[44px] px-3.5 border rounded-sm font-mono text-xs uppercase tracking-wider flex items-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                  selectMode
                    ? 'bg-[#18181B] border-[#F59E0B] text-[#F59E0B]'
                    : 'bg-[#111113] hover:bg-[#18181B] border-[#27272A] text-[#FAFAFA]'
                }`}
              >
                {selectMode ? <X className="w-4 h-4" /> : <CheckSquare className="w-4 h-4" />}
                <span>{selectMode ? 'Done' : 'Select'}</span>
              </button>
            )}

            <button
              type="button"
              onClick={onScanAgain}
              className="min-h-[44px] px-3.5 bg-[#F59E0B] hover:bg-[#D97706] text-[#09090B] font-semibold text-xs rounded-sm flex items-center gap-1.5 cursor-pointer"
            >
              <ScanFace className="w-4 h-4" />
              <span>Scan Again</span>
            </button>
          </div>
        </div>
      </header>

      <main
        className={`max-w-6xl w-full mx-auto flex-1 px-4 py-6 sm:px-6 ${
          selectMode ? 'pb-36' : ''
        }`}
      >
        {matches.length === 0 ? (
          <div className="max-w-md mx-auto my-12 bg-[#111113] border border-[#27272A] rounded p-6 sm:p-8 text-center">
            <ScanFace className="w-9 h-9 text-[#F59E0B] mx-auto mb-3" />
            <h2 className="text-lg font-semibold text-[#FAFAFA] mb-2">
              {totalIndexed === 0 ? 'No photos indexed yet' : 'No matching photos found'}
            </h2>
            <p className="text-sm text-[#A1A1AA] leading-relaxed mb-6">
              {totalIndexed === 0
                ? 'The photo index (data/meta.json and data/faces.bin) is currently empty. Index your photos in /admin-index and place both files in data/ before scanning.'
                : 'Try facing brighter, even light, removing sunglasses or hats, and holding your camera at eye level before scanning again.'}
            </p>
            <button
              type="button"
              onClick={onScanAgain}
              className="w-full min-h-[46px] bg-[#F59E0B] hover:bg-[#D97706] text-[#09090B] font-semibold text-sm rounded-sm flex items-center justify-center gap-2 cursor-pointer"
            >
              <ScanFace className="w-4 h-4" />
              <span>Try Scanning Again</span>
            </button>
          </div>
        ) : (
          <>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3 sm:gap-4">
              {visibleMatches.map((match, idx) => (
                <PhotoCard
                  key={match.id}
                  match={match}
                  index={idx}
                  selectMode={selectMode}
                  isSelected={selectedIds.has(match.id)}
                  onToggleSelect={handleToggleSelect}
                  onOpen={(openedIndex) => setLightboxIndex(openedIndex)}
                />
              ))}
            </div>

            {remaining > 0 && (
              <div className="mt-8 flex flex-col items-center gap-2">
                <p className="font-mono text-xs text-[#A1A1AA]">
                  Showing {visibleMatches.length} of {matches.length} matched photos
                </p>
                <button
                  type="button"
                  onClick={() => setVisibleCount((prev) => prev + BATCH_SIZE)}
                  className="min-h-[46px] px-6 bg-[#111113] hover:bg-[#18181B] border border-[#27272A] text-[#FAFAFA] font-mono text-xs uppercase tracking-widest rounded-sm cursor-pointer"
                >
                  Load More ({Math.min(BATCH_SIZE, remaining)} of {remaining} remaining)
                </button>
              </div>
            )}
          </>
        )}
      </main>

      {/* Sticky bottom multi-select action bar */}
      {selectMode && matches.length > 0 && (
        <div className="fixed bottom-0 inset-x-0 z-40 bg-[#111113]/95 backdrop-blur-sm border-t border-[#27272A] px-4 py-3 sm:px-6">
          <div className="max-w-6xl mx-auto flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="font-mono text-xs text-[#FAFAFA]">
                  {batchDownloading
                    ? `Starting download ${batchProgress.current} of ${batchProgress.total}...`
                    : `${selectedIds.size} selected`}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={allSelected ? handleClearSelection : handleSelectAll}
                  disabled={batchDownloading}
                  className="min-h-[44px] px-3 bg-[#18181B] hover:bg-[#27272A] disabled:opacity-50 border border-[#27272A] text-[#FAFAFA] font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
                >
                  {allSelected ? (
                    <Square className="w-3.5 h-3.5 text-[#A1A1AA]" />
                  ) : (
                    <CheckSquare className="w-3.5 h-3.5 text-[#F59E0B]" />
                  )}
                  <span>{allSelected ? 'Clear' : `Select All (${matches.length})`}</span>
                </button>

                {selectedIds.size > 0 && !allSelected && (
                  <button
                    type="button"
                    onClick={handleClearSelection}
                    disabled={batchDownloading}
                    className="min-h-[44px] px-3 bg-[#18181B] hover:bg-[#27272A] disabled:opacity-50 border border-[#27272A] text-[#A1A1AA] font-mono text-xs uppercase tracking-wider rounded-sm cursor-pointer disabled:cursor-not-allowed"
                  >
                    Clear
                  </button>
                )}

                {batchDownloading ? (
                  <button
                    type="button"
                    onClick={() => {
                      batchCancelRef.current = true;
                    }}
                    className="min-h-[44px] px-4 bg-[#18181B] hover:bg-[#27272A] border border-red-500/40 text-red-300 font-mono text-xs uppercase tracking-wider rounded-sm cursor-pointer"
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={handleDownloadSelected}
                    disabled={selectedIds.size === 0}
                    className="min-h-[44px] px-4 bg-[#F59E0B] hover:bg-[#D97706] disabled:bg-[#27272A] disabled:text-[#71717A] text-[#09090B] font-semibold text-xs rounded-sm flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
                  >
                    <Download className="w-4 h-4" />
                    <span>Download Selected ({selectedIds.size})</span>
                  </button>
                )}
              </div>
            </div>

            <p className="font-mono text-[11px] text-[#A1A1AA]">
              Direct downloads from Google Drive (no zipping). Allow multiple downloads if prompted.
            </p>
          </div>
        </div>
      )}

      {lightboxIndex !== null && (
        <Lightbox
          matches={matches}
          currentIndex={lightboxIndex}
          onClose={() => setLightboxIndex(null)}
          onNavigate={(nextIndex) => setLightboxIndex(nextIndex)}
        />
      )}
    </div>
  );
}
