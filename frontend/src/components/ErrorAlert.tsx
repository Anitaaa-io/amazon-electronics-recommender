import { AlertTriangle, RefreshCw } from "lucide-react";

interface ErrorAlertProps {
  message: string;
  onRetry?: () => void;
  title?: string;
}

export default function ErrorAlert({
  message,
  onRetry,
  title = "Service Connection Error",
}: ErrorAlertProps) {
  return (
    <div className="p-6 rounded-2xl bg-rose-950/30 border border-rose-500/30 text-rose-200 max-w-2xl mx-auto my-6 space-y-3">
      <div className="flex items-center gap-3">
        <div className="p-2 rounded-xl bg-rose-500/20 text-rose-400">
          <AlertTriangle className="w-5 h-5" />
        </div>
        <div>
          <h4 className="text-base font-semibold text-rose-100">{title}</h4>
          <p className="text-xs text-rose-300/80">FastAPI Recommendation Engine Communication</p>
        </div>
      </div>
      <p className="text-sm text-rose-200/90 leading-relaxed font-mono bg-rose-950/50 p-3 rounded-lg border border-rose-900/50 break-words">
        {message}
      </p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold transition-colors"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Retry Request
        </button>
      )}
    </div>
  );
}
