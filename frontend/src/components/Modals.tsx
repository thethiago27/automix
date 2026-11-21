import { useEffect } from 'react';
import { X } from 'lucide-react';
import { IconButton } from './ui';

/** Relatório visual (PNG) gerado junto com a exportação. */
export function DiagnosticLightbox({ url, onClose }: { url: string | null; onClose: () => void }) {
  useEffect(() => {
    if (!url) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [url, onClose]);

  if (!url) return null;
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Relatório visual do mix"
      onClick={onClose}
      className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-6"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="animate-fade-in relative max-w-[92vw] max-h-[90vh] studio-panel rounded-xl p-3 overflow-auto"
      >
        <IconButton label="Fechar" onClick={onClose} className="absolute top-4 right-4 bg-base/80">
          <X className="w-4 h-4" />
        </IconButton>
        <img src={url} alt="Relatório visual do mix: espectro e curvas de cada transição" className="max-w-full h-auto rounded-lg" />
      </div>
    </div>
  );
}
