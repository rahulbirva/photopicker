import { useEffect, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  ExternalLink,
  ImageOff,
  RefreshCw,
  Share2,
  X,
} from 'lucide-react';

function getPreviewUrl(id, retrySeed = 0) {
  return `https://drive.google.com/thumbnail?id=${encodeURIComponent(id)}&sz=w2000${
    retrySeed > 0 ? `&retry=${retrySeed}` : ''
  }`;
}

export default function Lightbox({ matches, currentIndex, onClose, onNavigate }) {
  const [retrySeed, setRetrySeed] = useState(0);
  const [imgStatus, setImgStatus] = useState('loading');
  const touchStartXRef = useRef(null);

  const current = matches[currentIndex];
  const hasPrev = currentIndex > 0;
  const hasNext = currentIndex < matches.length - 1;

  useEffect(() => {
    setImgStatus('loading');
    setRetrySeed(0);
  }, [currentIndex, current?.id]);

  // Preload adjacent full previews for instant swipe/arrow navigation
  useEffect(() => {
    const adjacent = [matches[currentIndex - 1], matches[currentIndex + 1]].filter(Boolean);
    for (const item of adjacent) {
      const img = new Image();
      img.referrerPolicy = 'no-referrer';
      img.src = getPreviewUrl(item.id);
    }
  }, [matches, currentIndex]);

  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    function handleKeyDown(e) {
      if (e.key === 'Escape') {
        onClose();
      } else if (e.key === 'ArrowLeft' && hasPrev) {
        onNavigate(currentIndex - 1);
      } else if (e.key === 'ArrowRight' && hasNext) {
        onNavigate(currentIndex + 1);
      }
    }

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [currentIndex, hasNext, hasPrev, onClose, onNavigate]);

  if (!current) {
    return null;
  }

  const previewUrl = getPreviewUrl(current.id, retrySeed);
  const downloadUrl = `https://drive.google.com/uc?export=download&id=${encodeURIComponent(
    current.id
  )}`;
  const driveViewUrl = `https://drive.google.com/file/d/${encodeURIComponent(current.id)}/view`;
  const canWebShare = typeof navigator !== 'undefined' && typeof navigator.share === 'function';

  async function handleShare() {
    if (!canWebShare) return;
    try {
      await navigator.share({
        title: 'Nithin & Soumya — Photo',
        text: 'Photo from Nithin & Soumya',
        url: driveViewUrl,
      });
    } catch (err) {
      if (err?.name !== 'AbortError') {
        console.warn('[Lightbox] Web Share failed:', err);
      }
    }
  }

  function handleTouchStart(e) {
    touchStartXRef.current = e.changedTouches?.[0]?.clientX ?? null;
  }

  function handleTouchEnd(e) {
    const startX = touchStartXRef.current;
    const endX = e.changedTouches?.[0]?.clientX;
    touchStartXRef.current = null;
    if (typeof startX !== 'number' || typeof endX !== 'number') return;

    const deltaX = endX - startX;
    if (deltaX > 50 && hasPrev) {
      onNavigate(currentIndex - 1);
    } else if (deltaX < -50 && hasNext) {
      onNavigate(currentIndex + 1);
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Photo preview"
      onTouchStart={handleTouchStart}
      onTouchEnd={handleTouchEnd}
      className="fixed inset-0 z-50 bg-[#09090B]/95 flex flex-col"
    >
      {/* Top bar */}
      <div className="flex items-center justify-between gap-2 sm:gap-3 px-3 sm:px-4 py-3 border-b border-[#27272A] bg-[#111113]">
        <div className="flex items-center gap-3 font-mono text-xs shrink-0">
          <span className="text-[#FAFAFA]">
            {currentIndex + 1} / {matches.length}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {canWebShare && (
            <button
              type="button"
              onClick={handleShare}
              aria-label="Share photo"
              className="min-h-[44px] px-3 sm:px-3.5 bg-[#18181B] hover:bg-[#27272A] border border-[#27272A] text-[#FAFAFA] font-medium text-xs rounded-sm flex items-center gap-1.5 cursor-pointer"
            >
              <Share2 className="w-4 h-4 text-[#F59E0B]" />
              <span className="hidden sm:inline">Share</span>
            </button>
          )}

          <a
            href={downloadUrl}
            target="_blank"
            rel="noopener noreferrer"
            aria-label="Download Original"
            className="min-h-[44px] px-3 sm:px-3.5 bg-[#F59E0B] hover:bg-[#D97706] text-[#09090B] font-semibold text-xs rounded-sm flex items-center gap-1.5"
          >
            <Download className="w-4 h-4" />
            <span className="sm:hidden">Download</span>
            <span className="hidden sm:inline">Download Original</span>
          </a>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close lightbox"
            className="min-h-[44px] min-w-[44px] bg-[#18181B] hover:bg-[#27272A] border border-[#27272A] text-[#FAFAFA] rounded-sm flex items-center justify-center cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Main image stage */}
      <div
        className="relative flex-1 flex items-center justify-center p-3 sm:p-8 overflow-hidden"
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            onClose();
          }
        }}
      >
        {imgStatus === 'loading' && (
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            <span className="font-mono text-xs uppercase tracking-widest text-[#A1A1AA]">
              Loading Full Preview...
            </span>
          </div>
        )}

        {imgStatus === 'error' ? (
          <div className="bg-[#111113] border border-[#27272A] rounded p-6 text-center max-w-sm">
            <ImageOff className="w-8 h-8 text-[#A1A1AA] mx-auto mb-3" />
            <p className="text-sm text-[#FAFAFA] mb-1">Preview failed to load</p>
            <p className="text-xs text-[#A1A1AA] mb-4">
              Google Drive may have rate-limited this preview request.
            </p>
            <div className="flex items-center justify-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setImgStatus('loading');
                  setRetrySeed((s) => s + 1);
                }}
                className="min-h-[44px] px-3.5 bg-[#F59E0B] hover:bg-[#D97706] text-[#09090B] font-semibold text-xs rounded-sm flex items-center gap-1.5 cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Retry</span>
              </button>
              <a
                href={driveViewUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="min-h-[44px] px-3.5 bg-[#18181B] hover:bg-[#27272A] border border-[#27272A] text-[#FAFAFA] text-xs rounded-sm flex items-center gap-1.5"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                <span>Open in Drive</span>
              </a>
            </div>
          </div>
        ) : (
          <img
            src={previewUrl}
            alt={`Matched event photo ${currentIndex + 1}`}
            referrerPolicy="no-referrer"
            onLoad={() => setImgStatus('loaded')}
            onError={() => setImgStatus('error')}
            className={`max-h-full max-w-full object-contain border border-[#27272A] bg-[#111113] transition-opacity duration-200 ${
              imgStatus === 'loaded' ? 'opacity-100' : 'opacity-0'
            }`}
          />
        )}

        {/* Previous button */}
        <button
          type="button"
          onClick={() => hasPrev && onNavigate(currentIndex - 1)}
          disabled={!hasPrev}
          aria-label="Previous photo"
          className="absolute left-3 sm:left-5 top-1/2 -translate-y-1/2 min-h-[48px] min-w-[48px] bg-[#111113] hover:bg-[#18181B] disabled:opacity-30 border border-[#27272A] text-[#FAFAFA] rounded-sm flex items-center justify-center cursor-pointer disabled:cursor-not-allowed"
        >
          <ChevronLeft className="w-5 h-5" />
        </button>

        {/* Next button */}
        <button
          type="button"
          onClick={() => hasNext && onNavigate(currentIndex + 1)}
          disabled={!hasNext}
          aria-label="Next photo"
          className="absolute right-3 sm:right-5 top-1/2 -translate-y-1/2 min-h-[48px] min-w-[48px] bg-[#111113] hover:bg-[#18181B] disabled:opacity-30 border border-[#27272A] text-[#FAFAFA] rounded-sm flex items-center justify-center cursor-pointer disabled:cursor-not-allowed"
        >
          <ChevronRight className="w-5 h-5" />
        </button>
      </div>
    </div>
  );
}
