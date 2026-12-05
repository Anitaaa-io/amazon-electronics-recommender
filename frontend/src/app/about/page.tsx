"use client";

import { useEffect, useState } from "react";
import {
  Cpu,
  Layers,
  Sparkles,
  Activity,
  Terminal,
  BarChart4,
} from "lucide-react";
import { api } from "@/lib/api";
import { OfflineMetrics } from "@/types/api";
import DataScienceShowcase from "@/components/DataScienceShowcase";

export default function AboutPage() {
  const [metrics, setMetrics] = useState<OfflineMetrics | null>(null);

  useEffect(() => {
    api
      .getMetrics()
      .then(setMetrics)
      .catch(() => {});
  }, []);

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-10 space-y-12">
      {/* Header */}
      <div className="space-y-3 max-w-3xl">
        <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/10 border border-amber-500/20 text-xs font-semibold text-amber-400">
          <Cpu className="w-3.5 h-3.5" /> Technical Architecture &amp; System Design
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold text-white tracking-tight">
          How the Amazon Electronics Recommender Works
        </h1>
        <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
          An in-depth explanation of the production multi-stage machine learning pipeline,
          retrieval channels, ranking models, and factual explainability engine.
        </p>
      </div>

      {/* Deep Data Science & ML Engineering Showcase — Prominently Above the Fold */}
      <DataScienceShowcase metricsTable={metrics?.metrics_table} />

      {/* System Architecture Flow Diagram */}
      <section className="space-y-6">
        <h2 className="text-xl font-bold text-white flex items-center gap-2">
          <Layers className="w-5 h-5 text-amber-400" /> Multi-Stage Inference Pipeline
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div className="p-5 rounded-2xl glass-card space-y-2 border-l-4 border-l-blue-500">
            <span className="text-[11px] font-mono text-blue-400 uppercase font-bold">Stage 1</span>
            <h3 className="text-sm font-bold text-white">Multi-Channel Retrieval</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Filters 368,228 catalog items down to top ~100 candidates in &lt;10ms via:
            </p>
            <ul className="text-[11px] text-slate-400 list-disc list-inside space-y-1 pt-1">
              <li>Implicit ALS Factor Dot Product (k=64)</li>
              <li>Sparse Item-Item CF Co-occurrence</li>
              <li>all-MiniLM-L6-v2 384-d Cosine Embeddings</li>
              <li>Category Bayesian Popularity</li>
            </ul>
          </div>

          <div className="p-5 rounded-2xl glass-card space-y-2 border-l-4 border-l-amber-500">
            <span className="text-[11px] font-mono text-amber-400 uppercase font-bold">Stage 2</span>
            <h3 className="text-sm font-bold text-white">Personalized Ranking</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Feature-engineered ranker scores and orders candidates:
            </p>
            <ul className="text-[11px] text-slate-400 list-disc list-inside space-y-1 pt-1">
              <li>Logistic Regression with cross-features</li>
              <li>User-Category historical affinity</li>
              <li>Price sensitivity &amp; interaction recency</li>
              <li>Weighted ALS + Semantic fusion</li>
            </ul>
          </div>

          <div className="p-5 rounded-2xl glass-card space-y-2 border-l-4 border-l-purple-500">
            <span className="text-[11px] font-mono text-purple-400 uppercase font-bold">Stage 3</span>
            <h3 className="text-sm font-bold text-white">MMR Diversity Reranking</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Balances ranking relevance and intra-list variety:
            </p>
            <ul className="text-[11px] text-slate-400 list-disc list-inside space-y-1 pt-1">
              <li>Maximal Marginal Relevance (&lambda; = 0.70)</li>
              <li>Semantic similarity penalty on redundancy</li>
              <li>Per-category ceiling cap (max 3 items/category)</li>
              <li>Self-information novelty weighting</li>
            </ul>
          </div>

          <div className="p-5 rounded-2xl glass-card space-y-2 border-l-4 border-l-emerald-500">
            <span className="text-[11px] font-mono text-emerald-400 uppercase font-bold">Stage 4</span>
            <h3 className="text-sm font-bold text-white">Factual Explainability</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Grounds predictions in verified quantitative signals:
            </p>
            <ul className="text-[11px] text-slate-400 list-disc list-inside space-y-1 pt-1">
              <li>Exact ALS collaborative factor strength</li>
              <li>Nearest historical liked product match</li>
              <li>Category preference verification</li>
              <li>Bayesian smoothed popularity score</li>
            </ul>
          </div>
        </div>
      </section>

      {/* Real Offline Evaluation Benchmark Table */}
      {metrics?.metrics_table && metrics.metrics_table.length > 0 && (
        <section className="space-y-6">
          <div className="space-y-1">
            <h2 className="text-xl font-bold text-white flex items-center gap-2">
              <BarChart4 className="w-5 h-5 text-emerald-400" /> Verified Offline Evaluation Matrix
            </h2>
            <p className="text-xs text-slate-400">
              Offline evaluation results generated by the evaluation harness across validation and test splits.
            </p>
          </div>

          <div className="overflow-x-auto rounded-2xl glass-panel border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-900/90 text-slate-400 uppercase font-mono border-b border-slate-800">
                <tr>
                  <th className="p-3.5">Model Architecture</th>
                  {Object.keys(metrics.metrics_table[0])
                    .filter((k) => k !== "Model")
                    .map((m) => (
                      <th key={m} className="p-3.5 text-right font-semibold whitespace-nowrap">
                        {m}
                      </th>
                    ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {metrics.metrics_table.map((row) => {
                  const metricKeys = Object.keys(metrics.metrics_table![0]).filter((k) => k !== "Model");
                  return (
                    <tr key={row.Model} className="hover:bg-slate-800/30 transition-colors">
                      <td className="p-3.5 font-sans font-semibold text-white whitespace-nowrap">
                        {row.Model}
                      </td>
                      {metricKeys.map((key) => {
                        const val = row[key];
                        return (
                          <td key={key} className="p-3.5 text-right text-slate-300">
                            {typeof val === "number" ? val.toFixed(4) : String(val ?? "")}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Two Frontends Architecture Note */}
      <section className="p-8 rounded-3xl glass-panel border border-slate-800 space-y-4">
        <h3 className="text-lg font-bold text-white flex items-center gap-2">
          <Terminal className="w-5 h-5 text-amber-400" /> Frontend Architecture: Dual Ecosystem
        </h3>
        <p className="text-sm text-slate-300 leading-relaxed">
          The project separates the user-facing customer experience from ML engineering analytics:
        </p>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
          <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
            <h4 className="text-sm font-bold text-amber-400 flex items-center gap-1.5">
              <Sparkles className="w-4 h-4" /> This Customer Website (Next.js 16)
            </h4>
            <p className="text-xs text-slate-400 leading-relaxed">
              Polished, responsive, recruiter-ready consumer application. Communicates with FastAPI via
              environment variables (<code className="text-amber-300">NEXT_PUBLIC_API_URL</code>) for real-time recommendations,
              catalog browsing, similar items, and conversational shopping.
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
            <h4 className="text-sm font-bold text-blue-400 flex items-center gap-1.5">
              <Activity className="w-4 h-4" /> Streamlit Application (app.py)
            </h4>
            <p className="text-xs text-slate-400 leading-relaxed">
              Maintained separately for ML researchers and data scientists. Provides model metric charts,
              latency benchmarking sliders, offline NDCG/MAP comparisons, and candidate retrieval breakdown.
            </p>
          </div>
        </div>
      </section>

      {/* Tech Stack Specs */}
      <section className="space-y-4">
        <h3 className="text-lg font-bold text-white">Full Technology Stack</h3>
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
          {[
            { name: "Next.js 16", desc: "React 19 & Turbopack" },
            { name: "FastAPI", desc: "Uvicorn Async REST" },
            { name: "Tailwind CSS", desc: "Modern v4 Design System" },
            { name: "Implicit ALS", desc: "Latent Factor CF" },
            { name: "MiniLM-L6", desc: "384-d Dense Embeddings" },
            { name: "MMR Algorithm", desc: "Intra-List Diversity" },
          ].map((item) => (
            <div key={item.name} className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-center space-y-1">
              <p className="text-xs font-bold text-white">{item.name}</p>
              <p className="text-[10px] text-slate-400">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
