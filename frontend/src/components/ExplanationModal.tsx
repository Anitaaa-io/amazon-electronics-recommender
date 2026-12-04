"use client";

import { X, Sparkles, Brain, Cpu, BarChart3, Tag, Check, ShieldCheck } from "lucide-react";
import { RecommendedItem } from "@/types/api";

interface ExplanationModalProps {
  item: RecommendedItem | null;
  onClose: () => void;
  userId?: string | number | null;
}

export default function ExplanationModal({ item, onClose, userId }: ExplanationModalProps) {
  if (!item) return null;

  const signals = item.contributing_signals || {};
  const alsScore = typeof signals.als_collaborative_score === "number" ? signals.als_collaborative_score : 0;
  const semScore = typeof signals.semantic_content_score === "number" ? signals.semantic_content_score : 0;
  const popScore = typeof signals.popularity_score === "number" ? signals.popularity_score : 0;
  const catAffinity = Boolean(signals.user_category_affinity);

  // Normalize scores for progress visual display (0-100%)
  const alsPercent = Math.min(100, Math.max(0, Math.round(alsScore * 100)));
  const semPercent = Math.min(100, Math.max(0, Math.round(semScore * 100)));
  const popPercent = Math.min(100, Math.max(0, Math.round(popScore * 100)));

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm animate-in fade-in duration-200">
      <div
        className="relative w-full max-w-2xl bg-slate-900 border border-slate-700/80 rounded-2xl shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-800 bg-slate-950/60">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-amber-500/20 text-amber-400 flex items-center justify-center border border-amber-500/30">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white flex items-center gap-2">
                Why Was This Recommended?
              </h3>
              <p className="text-xs text-slate-400">
                Ground-truth model inference signals & explainability
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
            aria-label="Close modal"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="p-6 space-y-6 max-h-[80vh] overflow-y-auto">
          {/* Target Product Summary */}
          <div className="p-4 rounded-xl bg-slate-800/60 border border-slate-700/60 flex flex-col sm:flex-row gap-4 justify-between items-start">
            <div className="space-y-1">
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <span className="px-2 py-0.5 rounded bg-slate-700/60 font-mono text-slate-300">
                  ID #{item.item_idx}
                </span>
                <span>•</span>
                <span>{item.brand}</span>
                <span>•</span>
                <span>{item.category}</span>
              </div>
              <h4 className="text-sm font-semibold text-white line-clamp-2">
                {item.title}
              </h4>
            </div>
            <div className="text-right whitespace-nowrap">
              <span className="text-lg font-bold text-amber-400">
                ${item.price.toFixed(2)}
              </span>
            </div>
          </div>

          {/* Primary Model Driver */}
          <div className="p-4 rounded-xl bg-gradient-to-r from-amber-500/10 via-amber-500/5 to-transparent border border-amber-500/20 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase font-bold tracking-wider text-amber-400 flex items-center gap-1.5">
                <Brain className="w-4 h-4" />
                Primary Recommendation Driver
              </span>
              <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/30">
                {item.primary_driver}
              </span>
            </div>
            <p className="text-sm text-slate-200 leading-relaxed font-medium">
              &ldquo;{item.explanation_text}&rdquo;
            </p>
            {userId && (
              <p className="text-xs text-slate-400 pt-1">
                Evaluated for User Target: <span className="font-mono text-amber-300">{userId}</span>
              </p>
            )}
          </div>

          {/* Quantitative Signal Decomposition */}
          <div className="space-y-4">
            <h5 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <BarChart3 className="w-4 h-4 text-blue-400" />
              Quantitative Signal Breakdown
            </h5>

            <div className="grid grid-cols-1 gap-3.5">
              {/* ALS Collaborative Score */}
              <div className="p-3.5 rounded-xl bg-slate-800/40 border border-slate-750 space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-medium text-slate-300 flex items-center gap-1.5">
                    <Cpu className="w-3.5 h-3.5 text-blue-400" />
                    ALS Latent Collaborative Score
                  </span>
                  <span className="font-mono text-slate-200 font-semibold">
                    {alsScore.toFixed(4)}
                  </span>
                </div>
                <div className="w-full bg-slate-700/60 rounded-full h-2 overflow-hidden">
                  <div
                    className="bg-blue-500 h-2 rounded-full transition-all duration-500"
                    style={{ width: `${alsPercent}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-400">
                  Computed via dot product of user & item latent factor vectors (rank 64, L2 reg 0.05).
                </p>
              </div>

              {/* Semantic Content Score */}
              <div className="p-3.5 rounded-xl bg-slate-800/40 border border-slate-750 space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-medium text-slate-300 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-purple-400" />
                    Semantic Embedding Cosine Similarity
                  </span>
                  <span className="font-mono text-slate-200 font-semibold">
                    {semScore.toFixed(4)}
                  </span>
                </div>
                <div className="w-full bg-slate-700/60 rounded-full h-2 overflow-hidden">
                  <div
                    className="bg-purple-500 h-2 rounded-full transition-all duration-500"
                    style={{ width: `${semPercent}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-400">
                  Computed via all-MiniLM-L6-v2 384-dimensional dense embeddings against historical likes.
                </p>
              </div>

              {/* Popularity Score */}
              <div className="p-3.5 rounded-xl bg-slate-800/40 border border-slate-750 space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-medium text-slate-300 flex items-center gap-1.5">
                    <Tag className="w-3.5 h-3.5 text-amber-400" />
                    Smoothed Popularity Score
                  </span>
                  <span className="font-mono text-slate-200 font-semibold">
                    {popScore.toFixed(4)}
                  </span>
                </div>
                <div className="w-full bg-slate-700/60 rounded-full h-2 overflow-hidden">
                  <div
                    className="bg-amber-500 h-2 rounded-full transition-all duration-500"
                    style={{ width: `${popPercent}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-400">
                  Bayesian smoothed positive interaction velocity normalized across catalog products.
                </p>
              </div>

              {/* Category Affinity */}
              <div className="p-3.5 rounded-xl bg-slate-800/40 border border-slate-750 flex items-center justify-between">
                <div>
                  <span className="text-xs font-medium text-slate-300 block">
                    User Category Affinity Match
                  </span>
                  <span className="text-[11px] text-slate-400">
                    Matches user&apos;s dominant historical electronics interaction category
                  </span>
                </div>
                <span
                  className={`px-3 py-1 rounded-full text-xs font-semibold flex items-center gap-1 ${catAffinity
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                      : "bg-slate-700/40 text-slate-400 border border-slate-700"
                    }`}
                >
                  {catAffinity ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-400" /> Matched
                    </>
                  ) : (
                    "Cross-Category Exploration"
                  )}
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="px-6 py-3.5 border-t border-slate-800 bg-slate-950/70 flex items-center justify-between text-xs text-slate-400">
          <span className="flex items-center gap-1.5">
            <ShieldCheck className="w-4 h-4 text-emerald-400" /> Verified Grounded Inferences
          </span>
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-white font-medium text-xs transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
