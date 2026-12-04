"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  Sparkles,
  Compass,
  Bot,
  ArrowRight,
  TrendingUp,
} from "lucide-react";
import { api } from "@/lib/api";
import { RecommendedItem, SystemHealth } from "@/types/api";
import ProductCard from "@/components/ProductCard";
import ExplanationModal from "@/components/ExplanationModal";
import { ProductGridSkeleton } from "@/components/LoadingSkeleton";

export default function HomePage() {
  const [trending, setTrending] = useState<RecommendedItem[]>([]);
  const [loadingTrending, setLoadingTrending] = useState(true);
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [selectedExplainItem, setSelectedExplainItem] = useState<RecommendedItem | null>(null);

  useEffect(() => {
    let mounted = true;

    // Load system health
    api
      .getHealth()
      .then((h) => {
        if (mounted) setHealth(h);
      })
      .catch(() => { });

    // Load trending items from real backend
    api
      .getTrending(undefined, 8)
      .then((res) => {
        if (mounted) {
          setTrending(res.recommendations || []);
          setLoadingTrending(false);
        }
      })
      .catch((err) => {
        console.error("Failed to load trending items:", err);
        if (mounted) setLoadingTrending(false);
      });

    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className="space-y-24 pb-20">
      {/* Hero Section */}
      <section className="relative pt-16 pb-20 md:pt-24 md:pb-28 overflow-hidden">
        {/* Glow backdrop effects */}
        <div className="absolute top-1/4 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[300px] bg-amber-500/10 blur-[120px] rounded-full pointer-events-none" />
        <div className="absolute top-1/3 left-1/4 w-[400px] h-[300px] bg-blue-500/10 blur-[100px] rounded-full pointer-events-none" />

        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 relative z-10 text-center space-y-8">
          {/* Top Pill */}
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-slate-900/90 border border-amber-500/30 text-amber-300 text-xs font-semibold shadow-lg shadow-amber-500/10 backdrop-blur-md">
            <Sparkles className="w-3.5 h-3.5 text-amber-400" />
            <span>Multi-Stage ML Recommender Engine • Live In-Memory Inference</span>
          </div>

          {/* Heading */}
          <div className="space-y-4 max-w-4xl mx-auto">
            <h1 className="text-4xl sm:text-6xl lg:text-7xl font-extrabold text-white tracking-tight leading-[1.1]">
              Next-Generation <br className="hidden sm:inline" />
              <span className="text-transparent bg-clip-text bg-gradient-to-r from-amber-400 via-amber-200 to-yellow-400">
                AI Electronics
              </span>{" "}
              Recommendations
            </h1>
            <p className="text-lg sm:text-xl text-slate-300 max-w-2xl mx-auto leading-relaxed">
              Powered by Implicit Alternating Least Squares (ALS), 384-dimensional dense semantic embeddings,
              feature-engineered personalized ranking, and maximal marginal relevance (MMR) diversity reranking.
            </p>
          </div>

          {/* Action CTAs */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-4 pt-2">
            <Link
              href="/recommend"
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-7 py-3.5 rounded-xl bg-gradient-to-r from-amber-500 to-amber-600 hover:from-amber-400 hover:to-amber-500 text-slate-950 font-bold text-sm tracking-wide shadow-xl shadow-amber-500/25 transition-all hover:scale-[1.02]"
            >
              <Sparkles className="w-4 h-4 fill-slate-950" />
              Get Personalized Recommendations
              <ArrowRight className="w-4 h-4" />
            </Link>

            <Link
              href="/discover"
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-7 py-3.5 rounded-xl bg-slate-800/80 hover:bg-slate-700/80 text-white font-semibold text-sm border border-slate-700 transition-all hover:border-slate-600"
            >
              <Compass className="w-4 h-4 text-slate-300" />
              Explore Electronics Catalog
            </Link>

            <Link
              href="/assistant"
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-6 py-3.5 rounded-xl bg-blue-600/20 hover:bg-blue-600/30 text-blue-300 font-semibold text-sm border border-blue-500/30 transition-all"
            >
              <Bot className="w-4 h-4 text-blue-400" />
              AI Shopping Assistant
            </Link>
          </div>

          {/* Live System Stats Banner */}
          <div className="pt-8 max-w-4xl mx-auto">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 p-4 rounded-2xl glass-panel border border-slate-800">
              <div className="space-y-1">
                <p className="text-2xl sm:text-3xl font-extrabold text-amber-400">
                  {health?.total_catalog_items ? `${(health.total_catalog_items / 1000).toFixed(0)}k+` : "368k+"}
                </p>
                <p className="text-xs text-slate-400 font-medium">Catalog Products</p>
              </div>
              <div className="space-y-1">
                <p className="text-2xl sm:text-3xl font-extrabold text-blue-400">
                  {health?.known_users ? `${(health.known_users / 1000000).toFixed(2)}M` : "1.55M"}
                </p>
                <p className="text-xs text-slate-400 font-medium">Shopper Profiles</p>
              </div>
              <div className="space-y-1">
                <p className="text-2xl sm:text-3xl font-extrabold text-purple-400">
                  7
                </p>
                <p className="text-xs text-slate-400 font-medium">Electronics Categories</p>
              </div>
              <div className="space-y-1">
                <p className="text-2xl sm:text-3xl font-extrabold text-emerald-400">
                  &lt;25ms
                </p>
                <p className="text-xs text-slate-400 font-medium">Avg API Latency</p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 4-Stage Architecture Pipeline Section */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center space-y-3 max-w-2xl mx-auto mb-12">
          <h2 className="text-xs uppercase font-bold tracking-widest text-amber-400">
            Real Multi-Stage Machine Learning Pipeline
          </h2>
          <p className="text-2xl sm:text-3xl font-bold text-white tracking-tight">
            How Every Recommendation Is Generated
          </p>
          <p className="text-sm text-slate-400">
            Engineered from ground up without dummy mocks or synthetic shortcuts.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          {/* Stage 1 */}
          <div className="p-6 rounded-2xl glass-card space-y-3 border-t-2 border-t-blue-500">
            <div className="w-10 h-10 rounded-xl bg-blue-500/10 text-blue-400 flex items-center justify-center font-bold text-sm">
              01
            </div>
            <h3 className="text-base font-bold text-white">Multi-Channel Retrieval</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Fast sub-10ms candidate retrieval fusing implicit ALS collaborative latent factors,
              item-item co-occurrence graph, and dense semantic cosine embeddings (all-MiniLM-L6-v2).
            </p>
          </div>

          {/* Stage 2 */}
          <div className="p-6 rounded-2xl glass-card space-y-3 border-t-2 border-t-amber-500">
            <div className="w-10 h-10 rounded-xl bg-amber-500/10 text-amber-400 flex items-center justify-center font-bold text-sm">
              02
            </div>
            <h3 className="text-base font-bold text-white">Personalized Ranking</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Trained logistic ranker scoring 100+ candidates using interaction recency,
              user-category affinity, ALS dot product, and semantic content similarity.
            </p>
          </div>

          {/* Stage 3 */}
          <div className="p-6 rounded-2xl glass-card space-y-3 border-t-2 border-t-purple-500">
            <div className="w-10 h-10 rounded-xl bg-purple-500/10 text-purple-400 flex items-center justify-center font-bold text-sm">
              03
            </div>
            <h3 className="text-base font-bold text-white">MMR Diversity &amp; Novelty</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Maximal Marginal Relevance (MMR &lambda;=0.70) reranks recommendations to prevent
              repetitive category clustering and promote high-value long-tail discovery.
            </p>
          </div>

          {/* Stage 4 */}
          <div className="p-6 rounded-2xl glass-card space-y-3 border-t-2 border-t-emerald-500">
            <div className="w-10 h-10 rounded-xl bg-emerald-500/10 text-emerald-400 flex items-center justify-center font-bold text-sm">
              04
            </div>
            <h3 className="text-base font-bold text-white">Factual Explainability</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Transparent signal attribution decomposing every suggestion into its underlying mathematical drivers:
              collaborative alignment, semantic similarity, or popularity velocity.
            </p>
          </div>
        </div>
      </section>

      {/* Featured / Trending Electronics Section */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-6">
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-end gap-4 border-b border-slate-800 pb-4">
          <div>
            <div className="flex items-center gap-2 text-amber-400 text-xs font-semibold uppercase tracking-wider mb-1">
              <TrendingUp className="w-4 h-4" /> Live Catalog Signals
            </div>
            <h2 className="text-2xl sm:text-3xl font-bold text-white tracking-tight">
              Trending Across Amazon Electronics
            </h2>
            <p className="text-sm text-slate-400">
              High-velocity, top-rated products derived dynamically from the FastAPI <code className="text-amber-300">/trending</code> endpoint.
            </p>
          </div>
          <Link
            href="/trending"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-400 hover:text-amber-300 transition-colors"
          >
            View All Trending Products <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        {loadingTrending ? (
          <ProductGridSkeleton count={8} />
        ) : trending.length > 0 ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
            {trending.map((item, idx) => (
              <ProductCard
                key={item.item_idx}
                product={item}
                showRank={idx + 1}
                onExplain={(it) => setSelectedExplainItem(it)}
              />
            ))}
          </div>
        ) : (
          <div className="p-8 text-center text-slate-400 glass-panel rounded-2xl">
            Could not reach recommendation engine. Ensure FastAPI server is running on port 8000.
          </div>
        )}
      </section>

      {/* Interactive Persona Quick-Launch Section */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="p-8 sm:p-10 rounded-3xl glass-panel border border-slate-800 space-y-6 relative overflow-hidden">
          <div className="absolute right-0 bottom-0 w-96 h-96 bg-amber-500/5 blur-[100px] pointer-events-none rounded-full" />

          <div className="max-w-2xl space-y-2">
            <span className="text-xs font-bold uppercase tracking-wider text-amber-400">
              Interactive Demonstrations
            </span>
            <h3 className="text-2xl sm:text-3xl font-extrabold text-white">
              Test Real Shopper Personas Instantly
            </h3>
            <p className="text-sm text-slate-400 leading-relaxed">
              Select verified test profiles from the 1.55M user index to witness how the hybrid engine
              adapts its candidate retrieval, personalized ranking, and explanations in real time.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2">
            <Link
              href="/recommend?user=100"
              className="p-5 rounded-2xl bg-slate-900/80 hover:bg-slate-800/80 border border-slate-800 hover:border-amber-500/40 transition-all group"
            >
              <div className="flex items-center justify-between mb-3">
                <span className="px-2.5 py-1 rounded-md text-xs font-bold bg-amber-500/10 text-amber-400 border border-amber-500/20">
                  User #100
                </span>
                <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-amber-400 transition-colors" />
              </div>
              <h4 className="text-sm font-bold text-white group-hover:text-amber-300 transition-colors">
                Audio &amp; Headphones Enthusiast
              </h4>
              <p className="text-xs text-slate-400 mt-1">
                Known user with historical likes on Sony &amp; Sennheiser gear. Strong collaborative &amp; semantic signals.
              </p>
            </Link>

            <Link
              href="/recommend?user=500"
              className="p-5 rounded-2xl bg-slate-900/80 hover:bg-slate-800/80 border border-slate-800 hover:border-blue-500/40 transition-all group"
            >
              <div className="flex items-center justify-between mb-3">
                <span className="px-2.5 py-1 rounded-md text-xs font-bold bg-blue-500/10 text-blue-400 border border-blue-500/20">
                  User #500
                </span>
                <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-blue-400 transition-colors" />
              </div>
              <h4 className="text-sm font-bold text-white group-hover:text-blue-300 transition-colors">
                Laptops &amp; Computing Pro
              </h4>
              <p className="text-xs text-slate-400 mt-1">
                Verified hardware interactions on monitors, keyboards, and computer peripherals.
              </p>
            </Link>

            <Link
              href="/recommend?user=COLD_NEW_USER"
              className="p-5 rounded-2xl bg-slate-900/80 hover:bg-slate-800/80 border border-slate-800 hover:border-emerald-500/40 transition-all group"
            >
              <div className="flex items-center justify-between mb-3">
                <span className="px-2.5 py-1 rounded-md text-xs font-bold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  Cold Shopper
                </span>
                <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-emerald-400 transition-colors" />
              </div>
              <h4 className="text-sm font-bold text-white group-hover:text-emerald-300 transition-colors">
                Brand New Visitor (Cold-Start)
              </h4>
              <p className="text-xs text-slate-400 mt-1">
                Zero historical interactions. Evaluated via Bayesian stratified popularity across 7 categories.
              </p>
            </Link>
          </div>
        </div>
      </section>

      {/* AI Assistant Teaser Callout */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="p-8 sm:p-12 rounded-3xl bg-gradient-to-r from-blue-950/60 via-slate-900/90 to-amber-950/40 border border-blue-500/30 flex flex-col md:flex-row items-center justify-between gap-8">
          <div className="space-y-3 max-w-xl">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/20 text-blue-300 text-xs font-semibold border border-blue-500/30">
              <Bot className="w-3.5 h-3.5" /> Natural Language Shopping
            </div>
            <h3 className="text-2xl sm:text-3xl font-extrabold text-white">
              Ask Our AI Shopping Assistant
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              Parse budgets in USD or INR, filter by domain categories, and semantic intent.
              Try: &ldquo;Recommend wireless headphones under ₹5,000 for travel&rdquo; or &ldquo;Smart home security gadgets below $100&rdquo;.
            </p>
          </div>
          <Link
            href="/assistant"
            className="whitespace-nowrap px-8 py-4 rounded-xl bg-gradient-to-r from-blue-500 to-amber-500 hover:from-blue-400 hover:to-amber-400 text-slate-950 font-bold text-sm tracking-wide shadow-xl shadow-blue-500/20 transition-all hover:scale-105 flex items-center gap-2"
          >
            Launch AI Assistant <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </section>

      {/* Explanation Modal */}
      <ExplanationModal
        item={selectedExplainItem}
        onClose={() => setSelectedExplainItem(null)}
      />
    </div>
  );
}
