"use client";

import {
  Activity,
  BarChart3,
  Binary,
  Boxes,
  Brain,
  Clock,
  Cpu,
  Database,
  Filter,
  GitBranch,
  Layers,
  Network,
  Scale,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  Zap,
} from "lucide-react";
import { MetricRow } from "@/types/api";

interface DataScienceShowcaseProps {
  metricsTable?: MetricRow[];
}

const DATASET_STATS = [
  {
    label: "Total Interactions",
    value: "15,473,536",
    sub: "80.12% positive (rating ≥ 4.0)",
    accent: "text-amber-400",
    border: "border-t-amber-500",
  },
  {
    label: "Unique Shoppers",
    value: "1,641,026",
    sub: "Mean 9.43 • Median 7 • Max 938",
    accent: "text-blue-400",
    border: "border-t-blue-500",
  },
  {
    label: "Electronics Catalog",
    value: "368,228",
    sub: "7 categories • Mean 42.02 interactions",
    accent: "text-purple-400",
    border: "border-t-purple-500",
  },
  {
    label: "Matrix Sparsity",
    value: "99.9974%",
    sub: "1999-06-13 to 2023-09-12 (25 yrs)",
    accent: "text-emerald-400",
    border: "border-t-emerald-500",
  },
];

const RATING_DISTRIBUTION = [
  { stars: "5.0 ★", count: "10,207,023", pct: 65.96, color: "bg-emerald-500" },
  { stars: "4.0 ★", count: "2,190,347", pct: 14.16, color: "bg-blue-500" },
  { stars: "3.0 ★", count: "1,074,820", pct: 6.95, color: "bg-amber-400" },
  { stars: "2.0 ★", count: "713,558", pct: 4.61, color: "bg-orange-500" },
  { stars: "1.0 ★", count: "1,287,788", pct: 8.32, color: "bg-rose-500" },
];

const USER_ACTIVITY_BUCKETS = [
  { bucket: "5–10 interactions", users: 1261652, pct: 76.88 },
  { bucket: "11–20 interactions", users: 282991, pct: 17.24 },
  { bucket: "21–50 interactions", users: 85849, pct: 5.23 },
  { bucket: "51–100 interactions", users: 8987, pct: 0.55 },
  { bucket: "> 100 interactions", users: 1547, pct: 0.09 },
];

const YEARLY_TREND = [
  { year: "1999", count: 92 },
  { year: "2001", count: 1648 },
  { year: "2003", count: 3701 },
  { year: "2005", count: 10728 },
  { year: "2007", count: 42944 },
  { year: "2009", count: 77239 },
  { year: "2011", count: 209323 },
  { year: "2013", count: 731470 },
  { year: "2015", count: 1483226 },
  { year: "2017", count: 1497596 },
  { year: "2019", count: 1663692 },
  { year: "2021", count: 1513168 },
  { year: "2023", count: 498477 },
];

const WORKFLOW_STEPS = [
  {
    phase: "Phase 1–3",
    title: "Chunked Ingestion & Cleaning",
    module: "src/data/ingestion_cleaning.py",
    summary:
      "Streams Electronics CSV in 500,000-row chunks, drops missing keys, enforces ratings in [1.0, 5.0], converts millisecond timestamps, derives binary relevance (rating ≥ 4.0), encodes contiguous int32 user_idx/item_idx, and writes zstd Parquet.",
    impact: "Produces clean, chronologically sorted 15.47M canonical interactions without loading full CSVs into RAM.",
    accent: "border-l-blue-500",
    badge: "text-blue-400 bg-blue-500/10 border-blue-500/20",
  },
  {
    phase: "Phase 4",
    title: "Exploratory Data Analysis",
    module: "src/eda/analyze.py",
    summary:
      "Quantifies 99.9974% interaction sparsity, positive skew (80.12% ≥ 4★), user activity buckets, and Pareto popularity concentration where the top 20% of items drive 76.67% of all interactions.",
    impact: "Directly motivated hybrid candidate fusion, Bayesian popularity smoothing, and MMR long-tail diversification.",
    accent: "border-l-amber-500",
    badge: "text-amber-400 bg-amber-500/10 border-amber-500/20",
  },
  {
    phase: "Phase 5",
    title: "Zero-Leakage Chronological Split",
    module: "src/evaluation/splits.py",
    summary:
      "Partitions sorted interactions into 80% Train (12.38M, 1999–2021), 10% Validation (1.55M, 2021–2022, 35,836 new users), and 10% Test (1.55M, 2022–2023, 47,506 new users) with verified monotonic timestamp invariants.",
    impact: "Prevents future interaction leakage and measures real cold-start generalization on unseen shoppers.",
    accent: "border-l-purple-500",
    badge: "text-purple-400 bg-purple-500/10 border-purple-500/20",
  },
  {
    phase: "Phase 9 & 12",
    title: "NLP & Ranking Feature Engineering",
    module: "src/models/nlp_features.py • ranking.py",
    summary:
      "Builds catalog NLP features across 368,228 items (mean 40.49 words, lexicon sentiment 0.506, top-5 TF-IDF terms) and 12 training-only ranking features combining ALS, semantic cosine, rank decay, user/item stats, and category affinity.",
    impact: "Encodes behavioral trust, popularity bias, and domain preference into a precomputed 253.6 MB feature store.",
    accent: "border-l-emerald-500",
    badge: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
  },
  {
    phase: "Phase 6–14",
    title: "Multi-Model Training & MMR Reranking",
    module: "src/models/*.py",
    summary:
      "Trains Popularity, sparse Item-Item CF, Implicit ALS (k=64), TF-IDF, all-MiniLM-L6-v2 384-d embeddings, Logistic Regression ranker, Cold-Start engine, and MMR reranker (λ=0.70, novelty=0.15, max 3/category).",
    impact: "Combines collaborative precision with semantic recall and +19.29% higher intra-list diversity.",
    accent: "border-l-rose-500",
    badge: "text-rose-400 bg-rose-500/10 border-rose-500/20",
  },
  {
    phase: "Phase 15–18",
    title: "Fast Retrieval, Explainability & Serving",
    module: "src/retrieval/* • recommendation_engine.py",
    summary:
      "Fuses 100 candidates in 28.77 ms mean (31.48 ms p95) using memory-mapped NumPy arrays and sparse slices, then attaches grounded signal breakdowns and natural-language explanations via FastAPI.",
    impact: "Eliminates full-catalog scans at inference time while keeping every recommendation auditable.",
    accent: "border-l-cyan-500",
    badge: "text-cyan-400 bg-cyan-500/10 border-cyan-500/20",
  },
];

const ML_MODELS = [
  {
    name: "Bayesian Popularity Baseline",
    file: "src/models/popularity.py",
    role: "Cold-Start & Trending Anchor",
    formula: "pos / (total + 10.0) × log(1 + total)",
    details:
      "Aggregates 12.38M training interactions across 317,408 active items with smoothing=10.0 so low-volume items with a single 5★ rating do not outrank established bestsellers.",
  },
  {
    name: "Item-Item Collaborative Filtering",
    file: "src/models/collaborative_filtering.py",
    role: "Sparse Co-Occurrence Retrieval",
    formula: "L2-normalized sparse cosine (top 50 neighbors, sim > 0.02)",
    details:
      "Constructs a CSR similarity matrix across the top 15,000 active items (≥2 interactions), enabling O(1) sparse row slicing from a user's last 5 liked products.",
  },
  {
    name: "Implicit ALS Matrix Factorization",
    file: "src/models/collaborative_filtering.py",
    role: "Primary Collaborative Latent Signal",
    formula: "factors=64 • regularization=0.05 • iterations=15",
    details:
      "Factorizes the 1.58M × 368k rating matrix into memory-mapped user_factors.npy (400.6 MB) and item_factors.npy (89.9 MB) for fast dot-product retrieval.",
  },
  {
    name: "Content-Based TF-IDF",
    file: "src/models/content_tfidf.py",
    role: "Lexical Metadata Discovery",
    formula: "TfidfVectorizer(max_features=10,000, stop_words='english')",
    details:
      "Builds sparse product vectors from titles, categories, brands, descriptions, and specs—delivering the highest catalog coverage@10 (6.69%) on long-tail items.",
  },
  {
    name: "Dense Semantic Embeddings",
    file: "src/models/embeddings.py",
    role: "Semantic Similarity, Cold Items & AI Chat",
    formula: "all-MiniLM-L6-v2 (384-d L2-normalized vectors)",
    details:
      "Encodes all 368,228 catalog items into product_embeddings.npy (539.4 MB mmap). Powers item-to-item similarity, user profile averaging, and lazy-loaded NL chat queries.",
  },
  {
    name: "Personalized Logistic Ranker",
    file: "src/models/ranking.py",
    role: "12-Feature Candidate Scoring",
    formula: "LogisticRegression(C=1.0, max_iter=200) + Z-score norm",
    details:
      "Trained on 5,000 sampled active users' candidate pairs using 12 standardized multi-source features combining ALS, semantic, rank decay, user/item stats, and category match.",
  },
];

const RANKER_COEFFICIENTS = [
  { feature: "als_score", coef: 8.6347, note: "Strongest positive collaborative driver" },
  { feature: "hybrid_score", coef: 3.8582, note: "0.60·ALS + 0.40·Semantic blend" },
  { feature: "item_interaction_count", coef: 0.8387, note: "Item historical volume" },
  { feature: "user_pos_count", coef: 0.6512, note: "User positive engagement depth" },
  { feature: "category_match", coef: 0.5949, note: "Matches user's top category" },
  { feature: "user_mean_rating", coef: 0.288, note: "User rating generosity baseline" },
  { feature: "item_mean_rating", coef: 0.2175, note: "Item average quality signal" },
  { feature: "user_interaction_count", coef: -0.1218, note: "Activity normalization offset" },
  { feature: "item_pos_count", coef: -0.7632, note: "Collinearity adjustment vs total count" },
  { feature: "item_pop_score", coef: -1.2552, note: "Curbs raw popularity dominance" },
  { feature: "semantic_score", coef: -6.6123, note: "Collinear offset against hybrid_score" },
  { feature: "candidate_rank", coef: -9.5532, note: "1/(rank+1) re-weighting across channels" },
];

const SUBSECTION_LINKS = [
  { id: "dataset", label: "Dataset Overview" },
  { id: "workflow", label: "Data Science Workflow" },
  { id: "models", label: "ML Models" },
  { id: "pipeline", label: "Hybrid Pipeline" },
  { id: "metrics", label: "Evaluation Metrics" },
  { id: "architecture", label: "System Architecture" },
];

export default function DataScienceShowcase({ metricsTable }: DataScienceShowcaseProps) {
  const maxYearCount = Math.max(...YEARLY_TREND.map((y) => y.count));
  const maxAbsCoef = Math.max(...RANKER_COEFFICIENTS.map((c) => Math.abs(c.coef)));

  const maxNdcg =
    metricsTable && metricsTable.length > 0
      ? Math.max(...metricsTable.map((r) => Number(r["NDCG@10"] || 0)), 0.0001)
      : 0.0042;
  const maxCoverage =
    metricsTable && metricsTable.length > 0
      ? Math.max(...metricsTable.map((r) => Number(r["Catalog_Coverage@10"] || 0)), 0.0001)
      : 0.0669;

  return (
    <div className="space-y-12">
      {/* Main Showcase Banner */}
      <section className="p-5 sm:p-7 rounded-3xl glass-panel border border-amber-500/30 shadow-lg shadow-amber-500/5 relative overflow-hidden space-y-5">
        <div className="absolute -right-24 -top-24 w-72 h-72 bg-amber-500/10 blur-[100px] rounded-full pointer-events-none" />
        <div className="absolute -left-24 -bottom-24 w-72 h-72 bg-blue-500/10 blur-[100px] rounded-full pointer-events-none" />

        <div className="relative z-10 space-y-3 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/10 border border-blue-500/25 text-xs font-semibold text-blue-300">
            <Brain className="w-3.5 h-3.5 text-blue-400" /> End-to-End ML Engineering &amp; Applied Data Science
          </div>
          <h2 className="text-2xl sm:text-4xl font-extrabold text-white tracking-tight">
            The Data Science Behind the Recommendations
          </h2>
          <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
            Every recommendation is produced by a verified, leakage-free pipeline built on{" "}
            <strong className="text-white">15.47M Amazon Electronics interactions</strong>—combining chunked Parquet
            ingestion, chronological train/val/test evaluation, multi-channel latent &amp; semantic retrieval, 12-feature
            logistic ranking, MMR diversity optimization, and deterministic signal attribution.
          </p>
        </div>

        {/* Section Jump Pills */}
        <div className="relative z-10 flex flex-wrap gap-2 pt-1">
          {SUBSECTION_LINKS.map((item) => (
            <a
              key={item.id}
              href={`#${item.id}`}
              className="px-3.5 py-1.5 rounded-full text-xs font-medium bg-slate-900/90 hover:bg-amber-500/15 text-slate-300 hover:text-amber-300 border border-slate-700/80 hover:border-amber-500/40 transition-colors"
            >
              {item.label}
            </a>
          ))}
        </div>
      </section>

      {/* 1. Dataset Overview */}
      <section id="dataset" className="scroll-mt-24 space-y-6">
        <div className="space-y-1">
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400 font-bold">
            01 • Dataset Overview &amp; Exploratory Analysis
          </span>
          <h3 className="text-xl sm:text-2xl font-bold text-white flex items-center gap-2">
            <Database className="w-5 h-5 text-amber-400" /> Amazon Electronics Scale &amp; Sparsity Profile
          </h3>
          <p className="text-xs sm:text-sm text-slate-400">
            Derived directly from <code className="text-amber-300">phase1_dataset_summary.json</code> and{" "}
            <code className="text-amber-300">phase4_eda_summary.json</code>.
          </p>
        </div>

        {/* 4 KPI Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {DATASET_STATS.map((stat) => (
            <div
              key={stat.label}
              className={`p-5 rounded-2xl glass-card border-t-2 ${stat.border} space-y-1.5`}
            >
              <p className="text-xs font-medium text-slate-400">{stat.label}</p>
              <p className={`text-2xl sm:text-3xl font-extrabold tracking-tight font-mono ${stat.accent}`}>
                {stat.value}
              </p>
              <p className="text-[11px] text-slate-400">{stat.sub}</p>
            </div>
          ))}
        </div>

        {/* EDA Charts Grid: Rating Distribution + User Activity + 25-Year Trend */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Rating Distribution */}
          <div className="p-5 rounded-2xl glass-panel border border-slate-800 space-y-4">
            <div className="flex items-center justify-between">
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <BarChart3 className="w-4 h-4 text-emerald-400" /> Rating Distribution
              </h4>
              <span className="text-[11px] font-mono text-emerald-400">80.12% Positive (≥4★)</span>
            </div>
            <div className="space-y-3">
              {RATING_DISTRIBUTION.map((r) => (
                <div key={r.stars} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-mono font-semibold text-slate-200">{r.stars}</span>
                    <span className="font-mono text-slate-400">
                      {r.count} <strong className="text-slate-200">({r.pct}%)</strong>
                    </span>
                  </div>
                  <div className="w-full h-2 rounded-full bg-slate-800/90 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${r.color} transition-all duration-500`}
                      style={{ width: `${r.pct}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <p className="text-[11px] text-slate-400 leading-relaxed pt-1 border-t border-slate-800/80">
              Ratings ≥ 4.0 define positive relevance (<code className="text-slate-300">is_relevant=True</code>) for
              ground-truth evaluation and feature aggregation.
            </p>
          </div>

          {/* User Activity & Long-Tail Skew */}
          <div className="p-5 rounded-2xl glass-panel border border-slate-800 space-y-4">
            <div className="flex items-center justify-between">
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Activity className="w-4 h-4 text-blue-400" /> User Interaction Buckets
              </h4>
              <span className="text-[11px] font-mono text-blue-400">1.64M Users</span>
            </div>
            <div className="space-y-3">
              {USER_ACTIVITY_BUCKETS.map((b) => (
                <div key={b.bucket} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">{b.bucket}</span>
                    <span className="font-mono text-slate-400">
                      {b.users.toLocaleString("en-US")} <strong className="text-slate-200">({b.pct}%)</strong>
                    </span>
                  </div>
                  <div className="w-full h-2 rounded-full bg-slate-800/90 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-blue-500"
                      style={{ width: `${Math.max(2, b.pct)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/20 text-[11px] text-amber-200/90 leading-relaxed">
              <strong className="text-amber-300">Long-Tail Pareto Skew:</strong> Top <strong>20%</strong> of catalog
              products capture <strong>76.67%</strong> of all interactions (24.5% generate 80%), requiring novelty &amp;
              MMR reranking to surface hidden gems.
            </div>
          </div>

          {/* Yearly Interactions Trend */}
          <div className="p-5 rounded-2xl glass-panel border border-slate-800 space-y-4 flex flex-col justify-between">
            <div className="flex items-center justify-between">
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-purple-400" /> 25-Year Interaction Volume
              </h4>
              <span className="text-[11px] font-mono text-purple-400">Peak 2019: 1.66M</span>
            </div>
            <div className="h-44 flex items-end gap-1.5 pt-4 pb-2 border-b border-slate-800">
              {YEARLY_TREND.map((item) => {
                const heightPct = Math.max(4, Math.round((item.count / maxYearCount) * 100));
                return (
                  <div key={item.year} className="flex-1 flex flex-col items-center gap-1.5 group h-full justify-end">
                    <div className="w-full flex items-end justify-center h-full">
                      <div
                        className="w-full rounded-t bg-gradient-to-t from-purple-600/80 to-amber-400/90 group-hover:from-amber-500 group-hover:to-amber-300 transition-all"
                        style={{ height: `${heightPct}%` }}
                        title={`${item.year}: ${item.count.toLocaleString("en-US")} interactions`}
                      />
                    </div>
                    <span className="text-[9px] font-mono text-slate-500 -rotate-45 origin-top-left translate-y-1">
                      {item.year.slice(2)}
                    </span>
                  </div>
                );
              })}
            </div>
            <p className="text-[11px] text-slate-400 leading-relaxed pt-2">
              Sampled odd-year bars from 1999 (92 rows) through peak 2019 (1,663,692 rows) to 2023 (498,477 rows),
              preserving chronological shopping evolution.
            </p>
          </div>
        </div>
      </section>

      {/* 2. Data Science Workflow */}
      <section id="workflow" className="scroll-mt-24 space-y-6">
        <div className="space-y-1">
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400 font-bold">
            02 • End-to-End Data Science Workflow
          </span>
          <h3 className="text-xl sm:text-2xl font-bold text-white flex items-center gap-2">
            <GitBranch className="w-5 h-5 text-blue-400" /> From Raw Logs to Leakage-Free Production Inference
          </h3>
        </div>

        {/* Chronological Split Visualization */}
        <div className="p-5 sm:p-6 rounded-2xl glass-panel border border-slate-800 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-sm font-bold text-white flex items-center gap-2">
              <Clock className="w-4 h-4 text-purple-400" /> Strict Chronological 80 / 10 / 10 Temporal Split
            </h4>
            <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
              Temporal Leakage Verified: train_max_ts ≤ val_min_ts ≤ test_min_ts
            </span>
          </div>

          <div className="w-full h-7 rounded-xl overflow-hidden flex text-[11px] font-mono font-bold shadow-inner">
            <div className="w-[80%] bg-blue-600/80 border-r border-slate-950 flex items-center justify-center text-white px-2 truncate">
              Train 80% • 12,378,828 rows
            </div>
            <div className="w-[10%] bg-amber-500/85 border-r border-slate-950 flex items-center justify-center text-slate-950 px-1 truncate">
              Val 10%
            </div>
            <div className="w-[10%] bg-emerald-500/85 flex items-center justify-center text-slate-950 px-1 truncate">
              Test 10%
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
              <p className="font-bold text-blue-400">Train (1999-06-13 → 2021-03-02)</p>
              <p className="text-slate-400 font-mono text-[11px]">1,584,375 users • 317,408 items</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
              <p className="font-bold text-amber-400">Validation (2021-03-02 → 2022-04-03)</p>
              <p className="text-slate-400 font-mono text-[11px]">678,309 users • 35,836 unseen cold users</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
              <p className="font-bold text-emerald-400">Test (2022-04-03 → 2023-09-12)</p>
              <p className="text-slate-400 font-mono text-[11px]">575,196 users • 47,506 unseen cold users</p>
            </div>
          </div>
        </div>

        {/* 6 Workflow Cards */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {WORKFLOW_STEPS.map((step) => (
            <div
              key={step.title}
              className={`p-5 rounded-2xl glass-card border-l-4 ${step.accent} flex flex-col justify-between gap-3`}
            >
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${step.badge}`}>
                    {step.phase}
                  </span>
                  <span className="text-[10px] font-mono text-slate-500 truncate">{step.module}</span>
                </div>
                <h4 className="text-sm font-bold text-white">{step.title}</h4>
                <p className="text-xs text-slate-400 leading-relaxed">{step.summary}</p>
              </div>
              <div className="pt-2.5 border-t border-slate-800/80 text-[11px] text-slate-300">
                <strong className="text-amber-300">Contribution:</strong> {step.impact}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 3. Machine Learning Models */}
      <section id="models" className="scroll-mt-24 space-y-6">
        <div className="space-y-1">
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400 font-bold">
            03 • Machine Learning Models &amp; Feature Importance
          </span>
          <h3 className="text-xl sm:text-2xl font-bold text-white flex items-center gap-2">
            <Cpu className="w-5 h-5 text-purple-400" /> Algorithms Trained &amp; Benchmarked in Repository
          </h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {ML_MODELS.map((m) => (
            <div key={m.name} className="p-5 rounded-2xl glass-card space-y-3">
              <div className="space-y-1">
                <span className="text-[10px] font-mono uppercase font-bold text-amber-400">{m.role}</span>
                <h4 className="text-sm font-bold text-white">{m.name}</h4>
                <p className="text-[11px] font-mono text-slate-500">{m.file}</p>
              </div>
              <div className="px-2.5 py-1.5 rounded-lg bg-slate-950/80 border border-slate-800 text-[11px] font-mono text-blue-300">
                {m.formula}
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">{m.details}</p>
            </div>
          ))}
        </div>

        {/* Personalized Ranker 12-Feature Coefficient Visualization */}
        <div className="p-6 rounded-2xl glass-panel border border-slate-800 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Binary className="w-4 h-4 text-amber-400" /> Learned Logistic Ranker Feature Weights (12 Standardized Features)
              </h4>
              <p className="text-xs text-slate-400 mt-0.5">
                Exact coefficients saved in <code className="text-amber-300">models/ranking/feature_importance.json</code>.
                Positive weights amplify relevance; negative coefficients rebalance rank decay and collinear popularity bias.
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-400">scikit-learn LogisticRegression</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-2.5 pt-2">
            {RANKER_COEFFICIENTS.map((item) => {
              const widthPct = Math.max(4, Math.round((Math.abs(item.coef) / maxAbsCoef) * 100));
              const isPos = item.coef >= 0;
              return (
                <div key={item.feature} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono text-slate-200">{item.feature}</span>
                    <span
                      className={`font-mono font-bold ${isPos ? "text-emerald-400" : "text-rose-400"}`}
                      title={item.note}
                    >
                      {isPos ? `+${item.coef.toFixed(4)}` : item.coef.toFixed(4)}
                    </span>
                  </div>
                  <div className="w-full h-2 rounded-full bg-slate-800/90 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${isPos ? "bg-emerald-500" : "bg-rose-500"}`}
                      style={{ width: `${widthPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* 4. Hybrid Recommendation Pipeline */}
      <section id="pipeline" className="scroll-mt-24 space-y-6">
        <div className="space-y-1">
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400 font-bold">
            04 • Hybrid Recommendation Pipeline &amp; Post-Processing
          </span>
          <h3 className="text-xl sm:text-2xl font-bold text-white flex items-center gap-2">
            <Network className="w-5 h-5 text-emerald-400" /> Sub-50ms Retrieval, MMR Diversity &amp; Cold-Start Resilience
          </h3>
        </div>

        {/* Visual Pipeline Diagram */}
        <div className="p-6 rounded-2xl glass-panel border border-slate-800 space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-5 gap-3 items-stretch">
            <div className="p-4 rounded-xl bg-slate-900/90 border border-blue-500/30 space-y-2">
              <span className="text-[10px] font-mono text-blue-400 font-bold uppercase">1. Retrieval</span>
              <h4 className="text-xs font-bold text-white">4-Channel Pool (100 Items)</h4>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                ALS (top 40) + Semantic (top 30) + Item-CF (top 30) + Category Popularity fill.
              </p>
              <p className="text-[11px] font-mono text-blue-300">p50: 27.91 ms • p95: 31.48 ms</p>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-700 space-y-2">
              <span className="text-[10px] font-mono text-slate-300 font-bold uppercase flex items-center gap-1">
                <Filter className="w-3 h-3 text-amber-400" /> 2. Filtering
              </span>
              <h4 className="text-xs font-bold text-white">Business Constraints</h4>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                Excludes already-seen training items and enforces <code className="text-slate-300">category</code> and{" "}
                <code className="text-slate-300">[min_price, max_price]</code>.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/90 border border-amber-500/30 space-y-2">
              <span className="text-[10px] font-mono text-amber-400 font-bold uppercase">3. Ranking</span>
              <h4 className="text-xs font-bold text-white">12-Feature Logistic Scorer</h4>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                Scores filtered candidates via Z-normalized <code className="text-slate-300">predict_proba()</code>{" "}
                fusing ALS, semantic, and user affinity.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/90 border border-purple-500/30 space-y-2">
              <span className="text-[10px] font-mono text-purple-400 font-bold uppercase flex items-center gap-1">
                <Scale className="w-3 h-3" /> 4. MMR Rerank
              </span>
              <h4 className="text-xs font-bold text-white">Diversity &amp; Novelty</h4>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                λ=0.70 relevance vs redundancy, novelty=0.15, max 3 items/category.
              </p>
              <p className="text-[11px] font-mono text-purple-300">+19.29% Intra-List Diversity</p>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/90 border border-emerald-500/30 space-y-2">
              <span className="text-[10px] font-mono text-emerald-400 font-bold uppercase flex items-center gap-1">
                <ShieldCheck className="w-3 h-3" /> 5. Explain
              </span>
              <h4 className="text-xs font-bold text-white">Grounded Attribution</h4>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                Outputs exact ALS, semantic cosine, popularity, and category affinity signals plus rationale text.
              </p>
            </div>
          </div>

          {/* Measured Highlights: Latency, MMR Impact, Cold-Start */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 border-t border-slate-800/80">
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1.5">
              <p className="text-xs font-bold text-blue-300 flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5" /> Retrieval Benchmark (500 Queries)
              </p>
              <p className="text-xs text-slate-300 font-mono">
                Mean: 28.77 ms • p95: 31.48 ms • p99: 41.76 ms
              </p>
              <p className="text-[11px] text-slate-400">
                Avoids scanning all 368,228 products during live serving (<code className="text-slate-300">phase17_fast_retrieval_metrics.json</code>).
              </p>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1.5">
              <p className="text-xs font-bold text-purple-300 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5" /> MMR Diversity Impact (1,000 Users)
              </p>
              <p className="text-xs text-slate-300 font-mono">
                ILD@10: 0.3240 → 0.3865 (+19.29%)
              </p>
              <p className="text-[11px] text-slate-400">
                Prevents single-category echo chambers and raises final test NDCG@10 to 0.0042 (<code className="text-slate-300">phase14_diversity_novelty_metrics.json</code>).
              </p>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1.5">
              <p className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
                <Boxes className="w-3.5 h-3.5" /> Cold-Start Guarantee (6,000 Users)
              </p>
              <p className="text-xs text-slate-300 font-mono">
                100% Non-Empty • Val HR@50: 0.072 • Cold Cosine: 0.8471
              </p>
              <p className="text-[11px] text-slate-400">
                Round-robin exploration across 7 categories for new users + MiniLM text matching for cold items (<code className="text-slate-300">phase13_cold_start_summary.json</code>).
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 5. Evaluation Metrics Charts (from Live /metrics) */}
      <section id="metrics" className="scroll-mt-24 space-y-6">
        <div className="space-y-1">
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400 font-bold">
            05 • Offline Evaluation Methodology &amp; Visual Comparison
          </span>
          <h3 className="text-xl sm:text-2xl font-bold text-white flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-emerald-400" /> Accuracy vs. Catalog Coverage Across 8 Benchmarked Models
          </h3>
          <p className="text-xs sm:text-sm text-slate-400 leading-relaxed max-w-4xl">
            At <strong className="text-slate-200">368,228 items</strong> and{" "}
            <strong className="text-slate-200">99.9974% sparsity</strong>, evaluating only Top-K hit accuracy misses
            filter-bubble collapse. We jointly track ranking metrics (<code className="text-slate-300">NDCG@10</code>,{" "}
            <code className="text-slate-300">HitRate@10</code>, <code className="text-slate-300">MRR@10</code>) and
            beyond-accuracy metrics (<code className="text-slate-300">Catalog Coverage@10</code>,{" "}
            <code className="text-slate-300">Intra-List Diversity@10</code>,{" "}
            <code className="text-slate-300">Novelty Self-Info@10</code>).
          </p>
        </div>

        {metricsTable && metricsTable.length > 0 ? (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* NDCG@10 Comparison */}
            <div className="p-5 rounded-2xl glass-panel border border-slate-800 space-y-4">
              <div className="flex items-center justify-between">
                <h4 className="text-sm font-bold text-white">Test NDCG@10 (Ranking Quality)</h4>
                <span className="text-[11px] font-mono text-amber-400">Best: 0.0042 (Ranker + MMR)</span>
              </div>
              <div className="space-y-2.5">
                {metricsTable.map((row) => {
                  const ndcg = Number(row["NDCG@10"] || 0);
                  const w = Math.max(2, Math.round((ndcg / maxNdcg) * 100));
                  const isBest = row.Model.includes("MMR");
                  return (
                    <div key={row.Model} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className={isBest ? "font-bold text-amber-300" : "text-slate-300"}>{row.Model}</span>
                        <span className="font-mono text-slate-200">{ndcg.toFixed(4)}</span>
                      </div>
                      <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${isBest ? "bg-amber-400" : "bg-blue-500/80"}`}
                          style={{ width: `${ndcg === 0 ? 1 : w}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Catalog Coverage@10 Comparison */}
            <div className="p-5 rounded-2xl glass-panel border border-slate-800 space-y-4">
              <div className="flex items-center justify-between">
                <h4 className="text-sm font-bold text-white">Catalog Coverage@10 (Discovery Breadth)</h4>
                <span className="text-[11px] font-mono text-emerald-400">Peak: 6.69% (Content TF-IDF)</span>
              </div>
              <div className="space-y-2.5">
                {metricsTable.map((row) => {
                  const cov = Number(row["Catalog_Coverage@10"] || 0);
                  const w = Math.max(2, Math.round((cov / maxCoverage) * 100));
                  return (
                    <div key={row.Model} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="text-slate-300">{row.Model}</span>
                        <span className="font-mono text-slate-200">{(cov * 100).toFixed(2)}%</span>
                      </div>
                      <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-emerald-500/85"
                          style={{ width: `${w}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        ) : (
          <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-400">
            Connect the FastAPI backend to load live benchmark bars from <code className="text-amber-300">/metrics</code>.
          </div>
        )}
      </section>

      {/* 6. Production System Architecture */}
      <section id="architecture" className="scroll-mt-24 space-y-6">
        <div className="space-y-1">
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400 font-bold">
            06 • Production Serving &amp; Memory Architecture
          </span>
          <h3 className="text-xl sm:text-2xl font-bold text-white flex items-center gap-2">
            <Layers className="w-5 h-5 text-amber-400" /> Full-Stack Deployment &amp; Artifact Optimization
          </h3>
        </div>

        <div className="p-6 rounded-2xl glass-panel border border-slate-800 space-y-5">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
              <p className="text-xs font-bold text-amber-400 uppercase font-mono">1. Client Edge (Vercel Free)</p>
              <p className="text-xs text-slate-300 font-semibold">Next.js 16 + React 19 + Tailwind CSS v4</p>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                Serves Discover, For You, Trending, Similar, Why Recs, AI Assistant, and Architecture routes over HTTPS,
                calling FastAPI via <code className="text-amber-300">NEXT_PUBLIC_API_URL</code>.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
              <p className="text-xs font-bold text-blue-400 uppercase font-mono">2. Inference API (FastAPI)</p>
              <p className="text-xs text-slate-300 font-semibold">Uvicorn (1 Worker) + RecommendationService</p>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                Loads precomputed feature stores in ~8.5s with zero inference retraining, locked CORS headers, and
                persistent SQLite interaction logging (<code className="text-blue-300">FeedbackManager</code>).
              </p>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
              <p className="text-xs font-bold text-emerald-400 uppercase font-mono">3. Memory Engineering</p>
              <p className="text-xs text-slate-300 font-semibold">3.08 GB Startup • 4.66 GB Peak RAM</p>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                Zero-copy <code className="text-emerald-300">mmap_mode=&apos;r&apos;</code> on 1.03 GB of factor/embedding
                matrices, shared <code className="text-emerald-300">product_catalog</code> DataFrame, contiguous{" "}
                <code className="text-emerald-300">user_idx</code> bounds, and lazy-loaded MiniLM encoder.
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
