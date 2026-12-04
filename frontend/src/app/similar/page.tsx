"use client";

import { useEffect, useState, useCallback, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { Sparkles, Search, Layers, Clock } from "lucide-react";
import { api } from "@/lib/api";
import { RecommendedItem, SimilarItemsResponse } from "@/types/api";
import ProductCard from "@/components/ProductCard";
import ExplanationModal from "@/components/ExplanationModal";
import { ProductGridSkeleton } from "@/components/LoadingSkeleton";
import ErrorAlert from "@/components/ErrorAlert";
import EmptyState from "@/components/EmptyState";

const QUICK_TEST_ITEMS = [
  { id: "0", label: "Sony Wireless Noise Canceling Headphones" },
  { id: "1", label: "Canon 4K UHD IPS Monitor" },
  { id: "200", label: "Logitech Ergonomic Mechanical Keyboard" },
  { id: "500", label: "Smart Fitness Watch with Heart Rate Monitor" },
];

function SimilarContent() {
  const searchParams = useSearchParams();
  const initialItem = searchParams.get("item") || "0";

  const [targetItem, setTargetItem] = useState<string>(initialItem);
  const [inputVal, setInputVal] = useState<string>("");
  const [topK] = useState<number>(10);
  const [similarData, setSimilarData] = useState<SimilarItemsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedExplainItem, setSelectedExplainItem] = useState<RecommendedItem | null>(null);

  const fetchSimilar = useCallback(async (itemId: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getSimilarItems(itemId, topK);
      setSimilarData(res);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Failed to retrieve similar items.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }, [topK]);

  useEffect(() => {
    if (!targetItem) return;
    let cancelled = false;
    (async () => {
      await Promise.resolve();
      if (cancelled) return;
      setLoading(true);
      setError(null);
      try {
        const res = await api.getSimilarItems(targetItem, topK);
        if (!cancelled) setSimilarData(res);
      } catch (err: unknown) {
        if (!cancelled) {
          const message = err instanceof Error ? err.message : "Failed to retrieve similar items.";
          setError(message);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [targetItem, topK]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (inputVal.trim()) {
      setTargetItem(inputVal.trim());
    }
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      {/* Header */}
      <div className="space-y-2">
        <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-blue-500/10 border border-blue-500/20 text-xs font-semibold text-blue-400">
          <Sparkles className="w-3.5 h-3.5" /> Dense Embedding Cosine Similarity
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold text-white tracking-tight">
          Item-to-Item Similarity Engine
        </h1>
        <p className="text-sm text-slate-400 max-w-2xl leading-relaxed">
          Find closely related electronics matching content semantics, acoustic properties, specs, and co-purchase patterns.
        </p>
      </div>

      {/* Input Console & Quick Items */}
      <div className="p-6 rounded-2xl glass-panel border border-slate-800 space-y-4">
        <form onSubmit={handleSubmit} className="flex gap-2 max-w-2xl">
          <div className="relative flex-1">
            <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" />
            <input
              type="text"
              placeholder="Enter product index (e.g. 0, 100, 250) or Amazon ASIN..."
              value={inputVal}
              onChange={(e) => setInputVal(e.target.value)}
              className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-blue-400"
            />
          </div>
          <button
            type="submit"
            className="px-6 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-white font-bold text-xs uppercase tracking-wider transition-colors shadow-lg shadow-blue-600/20"
          >
            Find Similar
          </button>
        </form>

        {/* Quick Picks */}
        <div className="space-y-1.5 pt-2 border-t border-slate-800/80">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Quick Select Benchmark Electronics:
          </span>
          <div className="flex flex-wrap gap-2">
            {QUICK_TEST_ITEMS.map((item) => (
              <button
                key={item.id}
                onClick={() => {
                  setTargetItem(item.id);
                  setInputVal("");
                }}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${targetItem === item.id
                    ? "bg-blue-500/20 border border-blue-500 text-blue-300 font-bold"
                    : "bg-slate-900 border border-slate-800 text-slate-300 hover:bg-slate-800"
                  }`}
              >
                #{item.id} • {item.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Metadata Bar */}
      {similarData && (
        <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
          <div className="flex items-center gap-3">
            <span className="px-2.5 py-0.5 rounded bg-blue-500/10 text-blue-300 font-medium">
              Target ID: #{similarData.item_id}
            </span>
            <span className="px-2.5 py-0.5 rounded bg-slate-800 text-slate-300">
              Strategy: {similarData.strategy}
            </span>
            <span className="flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-emerald-400" /> {similarData.latency_ms} ms
            </span>
          </div>
          <span className="flex items-center gap-1">
            <Layers className="w-3.5 h-3.5 text-blue-400" /> {similarData.count} Similar Items Found
          </span>
        </div>
      )}

      {/* Content Grid */}
      {error && <ErrorAlert message={error} onRetry={() => fetchSimilar(targetItem)} />}

      {loading ? (
        <ProductGridSkeleton count={topK} />
      ) : similarData && similarData.similar_items.length > 0 ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
          {similarData.similar_items.map((item, idx) => (
            <ProductCard
              key={item.item_idx}
              product={item}
              showRank={idx + 1}
              onExplain={(it) => setSelectedExplainItem(it)}
            />
          ))}
        </div>
      ) : (
        !error && (
          <EmptyState
            title="No Similar Products Found"
            description="The specified item ID was not found in the catalog index or embeddings matrix."
            onReset={() => {
              setTargetItem("0");
              setInputVal("");
            }}
          />
        )
      )}

      <ExplanationModal
        item={selectedExplainItem}
        onClose={() => setSelectedExplainItem(null)}
      />
    </div>
  );
}

export default function SimilarPage() {
  return (
    <Suspense fallback={<ProductGridSkeleton count={8} />}>
      <SimilarContent />
    </Suspense>
  );
}

