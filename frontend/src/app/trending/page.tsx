"use client";

import { useEffect, useState, useCallback } from "react";
import { Flame, Clock, Layers } from "lucide-react";
import { api } from "@/lib/api";
import { CategoryCount, RecommendedItem, TrendingResponse } from "@/types/api";
import ProductCard from "@/components/ProductCard";
import ExplanationModal from "@/components/ExplanationModal";
import { ProductGridSkeleton } from "@/components/LoadingSkeleton";
import ErrorAlert from "@/components/ErrorAlert";
import EmptyState from "@/components/EmptyState";

export default function TrendingPage() {
  const [selectedCategory, setSelectedCategory] = useState<string>("All");
  const [topK, setTopK] = useState<number>(12);
  const [categories, setCategories] = useState<CategoryCount[]>([]);
  const [trendingData, setTrendingData] = useState<TrendingResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedExplainItem, setSelectedExplainItem] = useState<RecommendedItem | null>(null);

  useEffect(() => {
    api.getCategories().then(setCategories).catch(console.error);
  }, []);

  const loadTrending = useCallback(async () => {
    await Promise.resolve();
    setLoading(true);
    setError(null);
    try {
      const res = await api.getTrending(selectedCategory, topK);
      setTrendingData(res);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Failed to load trending items.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }, [selectedCategory, topK]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      await Promise.resolve();
      if (cancelled) return;
      setLoading(true);
      setError(null);
      try {
        const res = await api.getTrending(selectedCategory, topK);
        if (!cancelled) setTrendingData(res);
      } catch (err: unknown) {
        if (!cancelled) {
          const message = err instanceof Error ? err.message : "Failed to load trending items.";
          setError(message);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedCategory, topK]);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      {/* Header */}
      <div className="space-y-2">
        <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/10 border border-amber-500/20 text-xs font-semibold text-amber-400">
          <Flame className="w-3.5 h-3.5 text-amber-400" /> Catalog Velocity &amp; Popularity
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold text-white tracking-tight">
          Trending Electronics
        </h1>
        <p className="text-sm text-slate-400 max-w-2xl leading-relaxed">
          High-interaction, high-rating electronics dynamically aggregated across catalog interactions
          using Bayesian smoothing and cold-start exploration.
        </p>
      </div>

      {/* Filter Tabs & Top-K selector */}
      <div className="p-4 rounded-2xl glass-panel border border-slate-800 space-y-4">
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
          <div className="flex items-center gap-2 overflow-x-auto max-w-full pb-1 no-scrollbar">
            <button
              onClick={() => setSelectedCategory("All")}
              className={`px-4 py-2 rounded-xl text-xs font-semibold whitespace-nowrap transition-all ${
                selectedCategory === "All"
                  ? "bg-amber-500 text-slate-950 shadow-md shadow-amber-500/20 font-bold"
                  : "bg-slate-900 border border-slate-800 text-slate-300 hover:bg-slate-800"
              }`}
            >
              All Categories
            </button>
            {categories.map((c) => (
              <button
                key={c.category}
                onClick={() => setSelectedCategory(c.category)}
                className={`px-4 py-2 rounded-xl text-xs font-semibold whitespace-nowrap transition-all ${
                  selectedCategory === c.category
                    ? "bg-amber-500 text-slate-950 shadow-md shadow-amber-500/20 font-bold"
                    : "bg-slate-900 border border-slate-800 text-slate-300 hover:bg-slate-800"
                }`}
              >
                {c.category}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2 whitespace-nowrap self-end sm:self-center">
            <span className="text-xs text-slate-400 font-medium">Show:</span>
            {[8, 12, 24].map((n) => (
              <button
                key={n}
                onClick={() => setTopK(n)}
                className={`px-3 py-1 rounded-lg text-xs font-semibold transition-colors ${
                  topK === n
                    ? "bg-slate-800 text-amber-400 border border-amber-500/40"
                    : "bg-slate-900 text-slate-400 hover:text-white"
                }`}
              >
                {n}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Metadata Bar */}
      {trendingData && (
        <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
          <div className="flex items-center gap-3">
            <span className="px-2.5 py-0.5 rounded bg-amber-500/10 text-amber-300 font-medium">
              Strategy: {trendingData.strategy}
            </span>
            <span className="flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-emerald-400" /> {trendingData.latency_ms} ms
            </span>
          </div>
          <span className="flex items-center gap-1">
            <Layers className="w-3.5 h-3.5 text-blue-400" /> Showing {trendingData.count} top items
          </span>
        </div>
      )}

      {/* Grid Content */}
      {error && <ErrorAlert message={error} onRetry={loadTrending} />}

      {loading ? (
        <ProductGridSkeleton count={topK} />
      ) : trendingData && trendingData.recommendations.length > 0 ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
          {trendingData.recommendations.map((item, idx) => (
            <ProductCard
              key={item.item_idx}
              product={item}
              showRank={idx + 1}
              onExplain={(it) => setSelectedExplainItem(it)}
            />
          ))}
        </div>
      ) : (
        !error && <EmptyState onReset={() => setSelectedCategory("All")} />
      )}

      <ExplanationModal
        item={selectedExplainItem}
        onClose={() => setSelectedExplainItem(null)}
      />
    </div>
  );
}
