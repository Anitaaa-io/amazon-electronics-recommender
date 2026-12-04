import { PackageSearch, ArrowLeft } from "lucide-react";
import Link from "next/link";

interface EmptyStateProps {
  title?: string;
  description?: string;
  actionText?: string;
  actionHref?: string;
  onReset?: () => void;
}

export default function EmptyState({
  title = "No Products Found",
  description = "No catalog products matched your selected filters, budget, or search criteria.",
  actionText,
  actionHref,
  onReset,
}: EmptyStateProps) {
  return (
    <div className="py-16 px-4 text-center max-w-md mx-auto space-y-4">
      <div className="w-16 h-16 rounded-2xl bg-slate-800/80 border border-slate-700 flex items-center justify-center mx-auto text-slate-400">
        <PackageSearch className="w-8 h-8 text-amber-400" />
      </div>
      <div className="space-y-1">
        <h3 className="text-lg font-bold text-white">{title}</h3>
        <p className="text-sm text-slate-400 leading-relaxed">{description}</p>
      </div>

      <div className="pt-2 flex justify-center gap-3">
        {onReset && (
          <button
            onClick={onReset}
            className="px-4 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-xs transition-colors shadow-lg shadow-amber-500/20"
          >
            Clear Filters
          </button>
        )}
        {actionHref && (
          <Link
            href={actionHref}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium text-xs transition-colors border border-slate-700"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            {actionText || "Go Back"}
          </Link>
        )}
      </div>
    </div>
  );
}
