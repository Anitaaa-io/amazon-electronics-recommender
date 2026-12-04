"use client";

import { useEffect, useState, useCallback, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import {
  Sparkles,
  User,
  SlidersHorizontal,
  Clock,
  Layers,
  History,
  Zap,
} from "lucide-react";
import { api } from "@/lib/api";
import {
  CategoryCount,
  RecommendationResponse,
  RecommendedItem,
  SampleUser,
  UserProfile,
} from "@/types/api";
import ProductCard from "@/components/ProductCard";
import ExplanationModal from "@/components/ExplanationModal";
import { ProductGridSkeleton } from "@/components/LoadingSkeleton";
import ErrorAlert from "@/components/ErrorAlert";
import EmptyState from "@/components/EmptyState";

function RecommendContent() {
  const searchParams = useSearchParams();
  const initialUser = searchParams.get("user") || "100";

  // State
  const [selectedUser, setSelectedUser] = useState<string>(initialUser);
  const [customUserInput, setCustomUserInput] = useState<string>("");
  const [sampleUsers, setSampleUsers] = useState<SampleUser[]>([]);
  const [userProfile, setUserProfile] = useState<UserProfile | null>(null);

  // Recommendation parameters
  const [topK, setTopK] = useState<number>(10);
  const [enableDiversity, setEnableDiversity] = useState<boolean>(true);
  const [categoryFilter, setCategoryFilter] = useState<string>("All");
  const [minPrice, setMinPrice] = useState<string>("");
  const [maxPrice, setMaxPrice] = useState<string>("");
  const [debouncedMinPrice, setDebouncedMinPrice] = useState<string>("");
  const [debouncedMaxPrice, setDebouncedMaxPrice] = useState<string>("");

  // Category list
  const [categories, setCategories] = useState<CategoryCount[]>([]);

  // Response & UI
  const [recData, setRecData] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [explainItem, setExplainItem] = useState<RecommendedItem | null>(null);

  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedMinPrice(minPrice);
      setDebouncedMaxPrice(maxPrice);
    }, 350);
    return () => clearTimeout(timer);
  }, [minPrice, maxPrice]);

  // Load sample users and categories
  useEffect(() => {
    api.getSampleUsers().then(setSampleUsers).catch(console.error);
    api.getCategories().then(setCategories).catch(console.error);
  }, []);

  // Fetch recommendations and user profile
  const fetchRecommendations = useCallback(async (targetUserId: string) => {
    setLoading(true);
    setError(null);
    try {
      const minP = debouncedMinPrice ? parseFloat(debouncedMinPrice) : undefined;
      const maxP = debouncedMaxPrice ? parseFloat(debouncedMaxPrice) : undefined;

      // 1. Fetch user profile
      api.getUserProfile(targetUserId)
        .then(setUserProfile)
        .catch(() => setUserProfile(null));

      // 2. Fetch recommendations from real FastAPI endpoint
      const res = await api.getRecommendations(targetUserId, {
        topK,
        enableDiversity,
        category: categoryFilter !== "All" ? categoryFilter : undefined,
        minPrice: minP,
        maxPrice: maxP,
      });

      setRecData(res);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Failed to load personalized recommendations.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }, [topK, enableDiversity, categoryFilter, debouncedMinPrice, debouncedMaxPrice]);

  useEffect(() => {
    if (!selectedUser) return;
    let cancelled = false;
    (async () => {
      await Promise.resolve();
      if (cancelled) return;
      setLoading(true);
      setError(null);
      try {
        const minP = debouncedMinPrice ? parseFloat(debouncedMinPrice) : undefined;
        const maxP = debouncedMaxPrice ? parseFloat(debouncedMaxPrice) : undefined;
        api.getUserProfile(selectedUser)
          .then((p) => { if (!cancelled) setUserProfile(p); })
          .catch(() => { if (!cancelled) setUserProfile(null); });
        const res = await api.getRecommendations(selectedUser, {
          topK,
          enableDiversity,
          category: categoryFilter !== "All" ? categoryFilter : undefined,
          minPrice: minP,
          maxPrice: maxP,
        });
        if (!cancelled) setRecData(res);
      } catch (err: unknown) {
        if (!cancelled) {
          const message = err instanceof Error ? err.message : "Failed to load personalized recommendations.";
          setError(message);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedUser, topK, enableDiversity, categoryFilter, debouncedMinPrice, debouncedMaxPrice]);

  const handleCustomUserSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (customUserInput.trim()) {
      setSelectedUser(customUserInput.trim());
    }
  };

  return (
    <div className="space-y-8">
      {/* Control Console: Demo Persona Selector & Engine Tuning */}
      <div className="p-6 rounded-2xl glass-panel border border-slate-800 space-y-6">
        {/* Row 1: Shopper Persona Selector */}
        <div className="space-y-3">
          <label className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
            <User className="w-4 h-4 text-amber-400" /> Select Demo Shopper Persona
          </label>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
            {sampleUsers.map((u) => {
              const isSelected = selectedUser === u.user_id;
              return (
                <button
                  key={u.user_id}
                  onClick={() => {
                    setSelectedUser(u.user_id);
                    setCustomUserInput("");
                  }}
                  className={`p-3 rounded-xl text-left transition-all border ${isSelected
                      ? "bg-amber-500/20 border-amber-500 text-white shadow-lg shadow-amber-500/10"
                      : "bg-slate-900/80 border-slate-800 text-slate-300 hover:bg-slate-800 hover:border-slate-700"
                    }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-[11px] font-mono font-bold text-amber-400">
                      {u.is_cold ? "Cold User" : `#${u.user_id}`}
                    </span>
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${u.is_cold ? "bg-emerald-400" : "bg-blue-400"
                        }`}
                    />
                  </div>
                  <p className="text-xs font-semibold truncate text-slate-200">
                    {u.top_category}
                  </p>
                  <p className="text-[10px] text-slate-400 mt-0.5">
                    {u.is_cold ? "0 items (New)" : `${u.interactions_count} past likes`}
                  </p>
                </button>
              );
            })}
          </div>

          {/* Custom User ID write-in */}
          <form onSubmit={handleCustomUserSubmit} className="flex gap-2 pt-1 max-w-md">
            <input
              type="text"
              placeholder="Or enter custom User ID / Index (e.g. 250)..."
              value={customUserInput}
              onChange={(e) => setCustomUserInput(e.target.value)}
              className="flex-1 px-3 py-2 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-amber-400"
            />
            <button
              type="submit"
              className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 font-semibold transition-colors border border-slate-700"
            >
              Load User
            </button>
          </form>
        </div>

        {/* Row 2: Live Engine Hyperparameters & Filters */}
        <div className="pt-4 border-t border-slate-800 grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
          {/* Top K */}
          <div>
            <div className="flex justify-between items-center mb-1">
              <label className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                Recommendation Count (Top-K)
              </label>
              <span className="text-xs font-bold text-amber-400 font-mono">{topK}</span>
            </div>
            <input
              type="range"
              min="5"
              max="30"
              step="5"
              value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value, 10))}
              className="w-full accent-amber-500 cursor-pointer"
            />
          </div>

          {/* Category Filter */}
          <div>
            <label className="block text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
              Category Constraint
            </label>
            <select
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white focus:outline-none focus:border-amber-400"
            >
              <option value="All">All Categories (Unconstrained)</option>
              {categories.map((c) => (
                <option key={c.category} value={c.category}>
                  {c.category}
                </option>
              ))}
            </select>
          </div>

          {/* Price Filters */}
          <div>
            <label className="block text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
              Price Range ($)
            </label>
            <div className="flex items-center gap-1.5">
              <input
                type="number"
                min="0"
                placeholder="Min"
                value={minPrice}
                onChange={(e) => setMinPrice(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white focus:outline-none focus:border-amber-400"
              />
              <span className="text-slate-500 text-xs">-</span>
              <input
                type="number"
                min="0"
                placeholder="Max"
                value={maxPrice}
                onChange={(e) => setMaxPrice(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white focus:outline-none focus:border-amber-400"
              />
            </div>
          </div>

          {/* MMR Diversity Toggle */}
          <div className="flex flex-col justify-end">
            <button
              onClick={() => setEnableDiversity(!enableDiversity)}
              className={`w-full flex items-center justify-between p-2.5 rounded-xl border text-xs font-semibold transition-all ${enableDiversity
                  ? "bg-purple-950/40 border-purple-500/50 text-purple-200"
                  : "bg-slate-900 border-slate-800 text-slate-400"
                }`}
            >
              <span className="flex items-center gap-1.5">
                <SlidersHorizontal className="w-3.5 h-3.5 text-purple-400" />
                MMR Diversity Reranking
              </span>
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-bold ${enableDiversity
                    ? "bg-purple-500 text-white"
                    : "bg-slate-800 text-slate-500"
                  }`}
              >
                {enableDiversity ? "ENABLED (λ=0.70)" : "DISABLED"}
              </span>
            </button>
          </div>
        </div>
      </div>

      {/* User Context & Live Inference Metadata Banner */}
      {recData && (
        <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <span className="px-2.5 py-1 rounded-md bg-amber-500/10 text-amber-400 border border-amber-500/20 font-semibold flex items-center gap-1.5">
              <Zap className="w-3.5 h-3.5" /> Strategy: {recData.strategy}
            </span>
            <span className="text-slate-400 flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-emerald-400" /> Latency:{" "}
              <strong className="text-slate-200 font-mono">{recData.latency_ms} ms</strong>
            </span>
            <span className="text-slate-400 flex items-center gap-1">
              <Layers className="w-3.5 h-3.5 text-blue-400" /> Products Returned:{" "}
              <strong className="text-slate-200 font-mono">{recData.count}</strong>
            </span>
          </div>

          {userProfile && userProfile.is_known_user && (
            <div className="text-slate-400 flex items-center gap-2">
              <History className="w-3.5 h-3.5 text-purple-400" />
              <span>
                User Interaction History: <strong className="text-white">{userProfile.history_count} items</strong>
              </span>
              {userProfile.top_category && (
                <span className="text-slate-400">
                  • Top Affinity: <strong className="text-amber-300">{userProfile.top_category}</strong>
                </span>
              )}
            </div>
          )}
        </div>
      )}

      {/* Recommendations Grid */}
      {error && (
        <ErrorAlert
          message={error}
          onRetry={() => fetchRecommendations(selectedUser)}
        />
      )}

      {loading ? (
        <ProductGridSkeleton count={topK} />
      ) : recData && recData.recommendations.length > 0 ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
          {recData.recommendations.map((item, idx) => (
            <ProductCard
              key={item.item_idx}
              product={item}
              userId={selectedUser}
              showRank={idx + 1}
              onExplain={(it) => setExplainItem(it)}
            />
          ))}
        </div>
      ) : (
        !error && (
          <EmptyState
            title="No Recommendations Generated"
            description="The candidate pool or price constraints filtered out all items. Try relaxing price boundaries or changing category filters."
            onReset={() => {
              setCategoryFilter("All");
              setMinPrice("");
              setMaxPrice("");
              fetchRecommendations(selectedUser);
            }}
          />
        )
      )}

      {/* Explanation Modal */}
      <ExplanationModal
        item={explainItem}
        userId={selectedUser}
        onClose={() => setExplainItem(null)}
      />
    </div>
  );
}

export default function RecommendPage() {
  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      {/* Header */}
      <div className="space-y-2">
        <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/10 border border-amber-500/20 text-xs font-semibold text-amber-400">
          <Sparkles className="w-3.5 h-3.5" /> Canonical Recommendation Engine
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold text-white tracking-tight">
          Recommended For You
        </h1>
        <p className="text-sm text-slate-400 max-w-2xl leading-relaxed">
          Real-time candidate retrieval, feature-engineered personalized ranking, and MMR diversity reranking
          tailored to the selected shopper persona.
        </p>
      </div>

      <Suspense fallback={<ProductGridSkeleton count={10} />}>
        <RecommendContent />
      </Suspense>
    </div>
  );
}

