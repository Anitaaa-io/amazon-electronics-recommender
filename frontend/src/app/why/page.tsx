"use client";

import { useEffect, useState, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import Image from "next/image";
import {
  ShieldCheck,
  Sparkles,
  Search,
  Layers,
  BarChart3,
  CheckCircle2,
  ArrowRight,
} from "lucide-react";
import { api } from "@/lib/api";
import { RecommendedItem } from "@/types/api";
import { getProductImage } from "@/lib/images";
import ErrorAlert from "@/components/ErrorAlert";

const PRESET_PAIRS = [
  {
    userId: "100",
    itemId: "0",
    label: "User #100 & Sony Noise-Canceling Headphones",
    scenario: "Known Active Shopper with strong audio affinity",
  },
  {
    userId: "101",
    itemId: "4",
    label: "User #101 & Wireless Bluetooth Earbuds",
    scenario: "Collaborative Filtering & Content Similarity Fusion",
  },
  {
    userId: "COLD_NEW_USER",
    itemId: "1",
    label: "Cold-Start User & Canon 4K UHD Monitor",
    scenario: "Zero interaction history, Category Popularity Fallback",
  },
  {
    userId: "100",
    itemId: "200",
    label: "User #100 & Ergonomic Keyboard",
    scenario: "Cross-category exploration with MMR diversity penalty",
  },
];

function WhyContent() {
  const searchParams = useSearchParams();
  const initialUser = searchParams.get("user") || "100";
  const initialItem = searchParams.get("item") || "0";

  const [userId, setUserId] = useState<string>(initialUser);
  const [itemId, setItemId] = useState<string>(initialItem);
  const [inputUser, setInputUser] = useState<string>(initialUser);
  const [inputItem, setInputItem] = useState<string>(initialItem);

  const [explanation, setExplanation] = useState<RecommendedItem | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!userId || !itemId) return;
    let cancelled = false;
    (async () => {
      await Promise.resolve();
      if (cancelled) return;
      setLoading(true);
      setError(null);
      try {
        const data = await api.getExplanation(userId.trim(), itemId.trim());
        if (!cancelled) setExplanation(data);
      } catch (err: unknown) {
        if (!cancelled) {
          const message = err instanceof Error ? err.message : "Failed to retrieve recommendation explanation.";
          setError(message);
          setExplanation(null);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [userId, itemId]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (inputUser.trim() && inputItem.trim()) {
      setUserId(inputUser.trim());
      setItemId(inputItem.trim());
    }
  };

  const handleSelectPreset = (presetUser: string, presetItem: string) => {
    setInputUser(presetUser);
    setInputItem(presetItem);
    setUserId(presetUser);
    setItemId(presetItem);
  };

  const signals = explanation?.contributing_signals || {};
  const alsScore = typeof signals.als_collaborative_score === "number" ? signals.als_collaborative_score : 0;
  const semScore = typeof signals.semantic_content_score === "number" ? signals.semantic_content_score : 0;
  const popScore = typeof signals.popularity_score === "number" ? signals.popularity_score : 0;
  const catAffinity = Boolean(signals.user_category_affinity);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-12">
      {/* Header */}
      <div className="space-y-3 max-w-3xl">
        <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-xs font-semibold text-emerald-400">
          <ShieldCheck className="w-3.5 h-3.5" /> Factual Recommendation Transparency
        </div>
        <h1 className="text-3xl sm:text-5xl font-extrabold text-white tracking-tight">
          Why This Recommendation?
        </h1>
        <p className="text-base text-slate-300 leading-relaxed">
          Inspect the exact quantitative and factual signals that drove any recommendation in our multi-stage
          pipeline. Zero black-box guesswork: see ALS latent factor alignment, dense MiniLM semantic similarity,
          historical category affinities, Bayesian popularity weights, and MMR diversity adjustments.
        </p>
      </div>

      {/* Preset Scenarios Selector */}
      <div className="p-6 rounded-2xl glass-panel border border-slate-800 space-y-4">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-amber-400" /> Test Verified Persona &amp; Catalog Scenarios
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {PRESET_PAIRS.map((p, idx) => (
            <button
              key={idx}
              onClick={() => handleSelectPreset(p.userId, p.itemId)}
              className={`p-3.5 rounded-xl text-left border transition-all ${
                userId === p.userId && itemId === p.itemId
                  ? "bg-amber-500/15 border-amber-500/40 text-amber-300 shadow-md shadow-amber-500/10"
                  : "bg-slate-900/80 border-slate-800 text-slate-300 hover:border-slate-700 hover:bg-slate-900"
              }`}
            >
              <div className="font-semibold text-xs text-white truncate">{p.label}</div>
              <div className="text-[11px] text-slate-400 mt-1 line-clamp-2">{p.scenario}</div>
            </button>
          ))}
        </div>

        {/* Custom Input Form */}
        <form onSubmit={handleSubmit} className="pt-3 border-t border-slate-800/80 flex flex-col sm:flex-row gap-3">
          <div className="flex-1">
            <label className="block text-[11px] font-semibold text-slate-400 mb-1">
              User ID or Identifier
            </label>
            <input
              type="text"
              value={inputUser}
              onChange={(e) => setInputUser(e.target.value)}
              placeholder="e.g. 100 or COLD_STRANGER"
              className="w-full px-3.5 py-2 rounded-xl bg-slate-950 border border-slate-800 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-amber-500"
            />
          </div>
          <div className="flex-1">
            <label className="block text-[11px] font-semibold text-slate-400 mb-1">
              Catalog Item Index (0 to 368,227)
            </label>
            <input
              type="text"
              value={inputItem}
              onChange={(e) => setInputItem(e.target.value)}
              placeholder="e.g. 0, 1, 4, 200"
              className="w-full px-3.5 py-2 rounded-xl bg-slate-950 border border-slate-800 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-amber-500"
            />
          </div>
          <div className="flex items-end">
            <button
              type="submit"
              className="w-full sm:w-auto px-5 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-xs flex items-center justify-center gap-1.5 transition-colors"
            >
              <Search className="w-3.5 h-3.5" /> Explain Prediction
            </button>
          </div>
        </form>
      </div>

      {/* Main Results Section */}
      {error && <ErrorAlert message={error} />}

      {loading ? (
        <div className="p-12 rounded-2xl glass-panel border border-slate-800 flex flex-col items-center justify-center text-center space-y-3">
          <div className="w-8 h-8 rounded-full border-2 border-amber-400 border-t-transparent animate-spin" />
          <p className="text-sm text-slate-400">
            Querying FastAPI explainability decomposition for User <span className="text-amber-300 font-mono">{userId}</span> and Item <span className="text-amber-300 font-mono">#{itemId}</span>...
          </p>
        </div>
      ) : explanation ? (
        <div className="space-y-8">
          {/* Target Product Summary Card */}
          <div className="p-6 rounded-2xl glass-card border border-slate-800 flex flex-col md:flex-row gap-6 items-center md:items-start">
            <div className="w-28 h-28 sm:w-36 sm:h-36 relative rounded-xl overflow-hidden bg-slate-900 border border-slate-800 shrink-0">
              <Image
                src={getProductImage(explanation.item_idx, explanation.category, explanation.title)}
                alt={explanation.title}
                fill
                sizes="(max-width: 768px) 112px, 144px"
                className="object-cover"
              />
            </div>
            <div className="flex-1 space-y-3 text-center md:text-left">
              <div className="flex flex-wrap items-center justify-center md:justify-start gap-2">
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20">
                  {explanation.category}
                </span>
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-slate-800 text-slate-300">
                  Brand: {explanation.brand || "Amazon Electronics"}
                </span>
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-mono text-slate-400 bg-slate-950 border border-slate-800">
                  Index #{explanation.item_idx}
                </span>
              </div>
              <h2 className="text-lg sm:text-xl font-bold text-white leading-snug">
                {explanation.title}
              </h2>
              <div className="flex items-center justify-center md:justify-start gap-3">
                <span className="text-2xl font-black text-amber-400">
                  ${explanation.price.toFixed(2)}
                </span>
                <Link
                  href={`/product/${explanation.item_idx}`}
                  className="inline-flex items-center gap-1 text-xs text-blue-400 hover:text-blue-300 font-medium"
                >
                  View Full Product Details <ArrowRight className="w-3.5 h-3.5" />
                </Link>
              </div>
            </div>
          </div>

          {/* Primary Model Driver & Factual Explanation */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="p-6 rounded-2xl glass-card border-l-4 border-l-amber-500 space-y-3 md:col-span-1">
              <span className="text-[11px] font-mono text-amber-400 uppercase font-bold">
                Primary Model Driver
              </span>
              <h3 className="text-xl font-extrabold text-white">
                {explanation.primary_driver}
              </h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                The multi-stage ranking model determined that this feature provided the highest positive contribution to the final recommendation score for this user-item pair.
              </p>
            </div>

            <div className="p-6 rounded-2xl glass-card border border-slate-800 space-y-3 md:col-span-2">
              <span className="text-[11px] font-mono text-emerald-400 uppercase font-bold flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5" /> Factual Rationale Synthesis
              </span>
              <p className="text-sm sm:text-base text-slate-200 leading-relaxed font-medium bg-slate-900/50 p-4 rounded-xl border border-slate-800/80">
                &ldquo;{explanation.explanation_text}&rdquo;
              </p>
              <p className="text-[11px] text-slate-400">
                Generated deterministically by the Explainability Engine from actual interaction logs and model weights.
              </p>
            </div>
          </div>

          {/* Quantitative Signal Decomposition Bars */}
          <div className="p-6 rounded-2xl glass-panel border border-slate-800 space-y-6">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-white flex items-center gap-2">
                  <BarChart3 className="w-4 h-4 text-amber-400" /> Decomposed Quantitative Signals
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Normalized relative values passed to the ranking model and diversity filter.
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500">Live Backend Response</span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* ALS Collaborative Score */}
              <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-semibold text-slate-300">ALS Collaborative Factor Score</span>
                  <span className="font-mono text-amber-400 font-bold">{alsScore.toFixed(4)}</span>
                </div>
                <div className="w-full bg-slate-800 h-2.5 rounded-full overflow-hidden">
                  <div
                    className="bg-amber-500 h-full rounded-full transition-all duration-700"
                    style={{ width: `${Math.min(100, Math.max(5, alsScore * 100))}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  Implicit Matrix Factorization (k=64 factors). Measures latent similarity between User #{userId} and this item across co-interaction histories.
                </p>
              </div>

              {/* Semantic Content Score */}
              <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-semibold text-slate-300">Dense Semantic Cosine Similarity</span>
                  <span className="font-mono text-blue-400 font-bold">{semScore.toFixed(4)}</span>
                </div>
                <div className="w-full bg-slate-800 h-2.5 rounded-full overflow-hidden">
                  <div
                    className="bg-blue-500 h-full rounded-full transition-all duration-700"
                    style={{ width: `${Math.min(100, Math.max(5, semScore * 100))}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  Cosine similarity from all-MiniLM-L6-v2 384-dimensional embeddings comparing item title and content features against user interaction profile.
                </p>
              </div>

              {/* Popularity Velocity Score */}
              <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-semibold text-slate-300">Bayesian Popularity Score</span>
                  <span className="font-mono text-emerald-400 font-bold">{popScore.toFixed(4)}</span>
                </div>
                <div className="w-full bg-slate-800 h-2.5 rounded-full overflow-hidden">
                  <div
                    className="bg-emerald-500 h-full rounded-full transition-all duration-700"
                    style={{ width: `${Math.min(100, Math.max(5, popScore * 100))}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  Interaction velocity smoothed with a global Bayesian prior across ratings and volume. Crucial for cold-start exploration.
                </p>
              </div>

              {/* User-Category Affinity */}
              <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-semibold text-slate-300">User Historical Category Match</span>
                  <span
                    className={`font-semibold px-2 py-0.5 rounded text-[10px] ${
                      catAffinity ? "bg-emerald-500/20 text-emerald-400" : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {catAffinity ? "MATCH (High Affinity)" : "EXPLORATION / DIVERSE"}
                  </span>
                </div>
                <div className="w-full bg-slate-800 h-2.5 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${
                      catAffinity ? "bg-emerald-500 w-full" : "bg-slate-700 w-1/4"
                    }`}
                  />
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  Indicates whether &apos;{explanation.category}&apos; is among the user&apos;s most frequent interaction categories in historical shopping logs.
                </p>
              </div>
            </div>
          </div>

          {/* Deep Architectural Guide */}
          <div className="p-6 rounded-2xl glass-card border border-slate-800 space-y-4">
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-purple-400" /> How Our Engine Formulates Explainability
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-slate-300">
              <div className="p-4 rounded-xl bg-slate-900/50 border border-slate-800/60 space-y-1.5">
                <h4 className="font-bold text-white text-sm">1. Candidate Retrieval</h4>
                <p className="text-slate-400 leading-relaxed">
                  Extracts top 100 item candidates across 4 parallel pathways (ALS, co-occurrence graph, dense embeddings, and trending). Each pathway attaches candidate confidence weights.
                </p>
              </div>
              <div className="p-4 rounded-xl bg-slate-900/50 border border-slate-800/60 space-y-1.5">
                <h4 className="font-bold text-white text-sm">2. Feature Decomposition</h4>
                <p className="text-slate-400 leading-relaxed">
                  For each candidate, the explainer decomposes the logistic ranking score into individual model weights &times; feature values, isolating the single highest contributing factor.
                </p>
              </div>
              <div className="p-4 rounded-xl bg-slate-900/50 border border-slate-800/60 space-y-1.5">
                <h4 className="font-bold text-white text-sm">3. MMR Variety &amp; Novelty</h4>
                <p className="text-slate-400 leading-relaxed">
                  Maximal Marginal Relevance penalizes items that are redundantly similar to items already selected in the top-K list (&lambda;=0.70), guaranteeing diverse categories.
                </p>
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export default function WhyPage() {
  return (
    <Suspense
      fallback={
        <div className="max-w-7xl mx-auto px-4 py-16 text-center text-slate-400">
          Loading explanation engine...
        </div>
      }
    >
      <WhyContent />
    </Suspense>
  );
}
