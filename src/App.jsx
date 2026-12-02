import { Suspense, lazy, useEffect } from 'react';
import ScannerApp from './pages/ScannerApp.jsx';

const DevIndexer = import.meta.env.DEV
  ? lazy(() => import('./pages/Indexer.jsx'))
  : null;

function isAdminPath() {
  const path = window.location.pathname;
  return path === '/admin-index' || path === '/admin-index/';
}

export default function App() {
  const adminRequested = isAdminPath();

  useEffect(() => {
    if (!import.meta.env.DEV && adminRequested) {
      window.location.replace('/');
    }
  }, [adminRequested]);

  if (!import.meta.env.DEV && adminRequested) {
    return null;
  }

  if (import.meta.env.DEV && adminRequested && DevIndexer) {
    return (
      <Suspense
        fallback={
          <div className="min-h-dvh w-full bg-[#09090B] flex items-center justify-center">
            <span className="font-mono text-xs uppercase tracking-widest text-[#A1A1AA]">
              Loading Local Indexer...
            </span>
          </div>
        }
      >
        <DevIndexer />
      </Suspense>
    );
  }

  return <ScannerApp />;
}
