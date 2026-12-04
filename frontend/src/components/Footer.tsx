import Link from "next/link";
import { Cpu, ExternalLink, Activity, Database, Layers, ShieldCheck } from "lucide-react";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export default function Footer() {
  return (
    <footer className="mt-auto border-t border-slate-800/80 bg-slate-950/80 text-slate-400">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
          {/* Brand & Mission */}
          <div className="md:col-span-2 space-y-4">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-amber-500/20 text-amber-400 flex items-center justify-center border border-amber-500/30">
                <Cpu className="w-4 h-4" />
              </div>
              <span className="font-bold text-white text-base">
                Amazon Electronics Recommendation Platform
              </span>
            </div>
            <p className="text-sm text-slate-400 max-w-md leading-relaxed">
              An end-to-end, multi-stage recommender system combining Implicit ALS collaborative filtering,
              MiniLM semantic embeddings, logistic personalized ranking, and MMR diversity reranking. Built for real-world e-commerce scale.
            </p>
            <div className="flex flex-wrap gap-2 pt-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-slate-900 border border-slate-800 text-slate-300">
                <Layers className="w-3 h-3 text-amber-400" /> 368k+ Products
              </span>
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-slate-900 border border-slate-800 text-slate-300">
                <Database className="w-3 h-3 text-blue-400" /> 1.55M Active Users
              </span>
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-slate-900 border border-slate-800 text-slate-300">
                <ShieldCheck className="w-3 h-3 text-emerald-400" /> Factual Explainability
              </span>
            </div>
          </div>

          {/* Platform Navigation */}
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200 mb-3">
              Platform Pages
            </h4>
            <ul className="space-y-2 text-sm">
              <li>
                <Link href="/discover" className="hover:text-amber-400 transition-colors">
                  Catalog Discovery
                </Link>
              </li>
              <li>
                <Link href="/recommend" className="hover:text-amber-400 transition-colors">
                  Personalized Recommendations
                </Link>
              </li>
              <li>
                <Link href="/trending" className="hover:text-amber-400 transition-colors">
                  Trending & Cold-Start
                </Link>
              </li>
              <li>
                <Link href="/similar" className="hover:text-amber-400 transition-colors">
                  Similar Products Engine
                </Link>
              </li>
              <li>
                <Link href="/why" className="hover:text-amber-400 transition-colors">
                  Why This Recommendation
                </Link>
              </li>
              <li>
                <Link href="/assistant" className="hover:text-amber-400 transition-colors">
                  AI Shopping Assistant
                </Link>
              </li>
              <li>
                <Link href="/about" className="hover:text-amber-400 transition-colors">
                  ML Architecture & Benchmarks
                </Link>
              </li>
            </ul>
          </div>

          {/* Engine Specs */}
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200 mb-3">
              Engine Specs
            </h4>
            <ul className="space-y-2 text-sm text-slate-400">
              <li className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-amber-400"></span>
                FastAPI High-Throughput REST
              </li>
              <li className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-blue-400"></span>
                Next.js 16 + React 19 + Tailwind
              </li>
              <li className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-purple-400"></span>
                Sentence-Transformers Embeddings
              </li>
              <li className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                MMR Diversity Optimization
              </li>
              <li className="pt-2">
                <a
                  href={`${API_BASE_URL}/docs`}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 text-xs text-amber-400 hover:text-amber-300 font-medium"
                >
                  <Activity className="w-3.5 h-3.5" />
                  FastAPI OpenAPI Docs
                  <ExternalLink className="w-3 h-3" />
                </a>
              </li>
            </ul>
          </div>
        </div>

        <div className="mt-10 pt-6 border-t border-slate-900 flex flex-col sm:flex-row items-center justify-between text-xs text-slate-500 gap-4">
          <p>© 2026 Amazon Electronics Recommendation System. Production ML Showcase.</p>
          <p className="text-slate-400">
            Backend API: <code className="text-amber-300">{API_BASE_URL}</code>
          </p>
        </div>
      </div>
    </footer>
  );
}
