"use client";

import { useEffect, useState, use } from "react";
import Link from "next/link";
import Image from "next/image";
import {
  Tag,
  Heart,
  CheckCircle2,
  ArrowLeft,
  Sparkles,
  ChevronRight,
} from "lucide-react";
import { api } from "@/lib/api";
import { CatalogProduct, RecommendedItem, SimilarItemsResponse } from "@/types/api";
import { getProductImage } from "@/lib/images";
import ProductCard from "@/components/ProductCard";
import ExplanationModal from "@/components/ExplanationModal";
import { ProductCardSkeleton, ProductDetailSkeleton } from "@/components/LoadingSkeleton";
import ErrorAlert from "@/components/ErrorAlert";

export default function ProductDetailsPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const resolvedParams = use(params);
  const productId = resolvedParams.id;

  const [product, setProduct] = useState<CatalogProduct | null>(null);
  const [similarData, setSimilarData] = useState<SimilarItemsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [similarLoading, setSimilarLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [liked, setLiked] = useState(false);
  const [imgError, setImgError] = useState(false);
  const [feedbackSaved, setFeedbackSaved] = useState(false);
  const [selectedExplainItem, setSelectedExplainItem] = useState<RecommendedItem | null>(null);

  useEffect(() => {
    let mounted = true;

    (async () => {
      await Promise.resolve();
      if (!mounted) return;
      setLoading(true);
      setError(null);
      try {
        const data = await api.getProductDetails(productId);
        if (!mounted) return;
        setProduct(data);
        setLoading(false);

        setSimilarLoading(true);
        try {
          const sim = await api.getSimilarItems(data.item_idx, 8);
          if (mounted) setSimilarData(sim);
        } catch (err) {
          console.error("Failed to load similar items:", err);
        } finally {
          if (mounted) setSimilarLoading(false);
        }
      } catch (err: unknown) {
        if (!mounted) return;
        const msg = err instanceof Error ? err.message : "Failed to load product details.";
        setError(msg);
        setLoading(false);
      }
    })();

    return () => {
      mounted = false;
    };
  }, [productId]);

  const handleFeedback = async (action: string) => {
    if (!product) return;
    try {
      await api.postFeedback("SESSION_USER", product.item_idx, action);
      if (action === "like") setLiked(!liked);
      setFeedbackSaved(true);
      setTimeout(() => setFeedbackSaved(false), 2500);
    } catch {
      // Non-blocking
    }
  };

  if (loading) {
    return <ProductDetailSkeleton />;
  }

  if (error || !product) {
    return (
      <div className="max-w-4xl mx-auto px-4 py-16">
        <ErrorAlert
          message={error || "Product not found in current catalog index."}
          title="Product Lookup Error"
        />
        <div className="text-center pt-4">
          <Link
            href="/discover"
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-slate-800 text-xs text-slate-300 font-semibold"
          >
            <ArrowLeft className="w-4 h-4" /> Return to Catalog Discover
          </Link>
        </div>
      </div>
    );
  }

  const imageUrl = getProductImage(product.item_idx, product.category, product.title);
  const asin = product.parent_asin || product.asin || `ITEM-${product.item_idx}`;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-12">
      {/* Breadcrumb Navigation */}
      <nav className="flex items-center gap-2 text-xs text-slate-400">
        <Link href="/" className="hover:text-amber-400 transition-colors">
          Home
        </Link>
        <ChevronRight className="w-3.5 h-3.5 text-slate-600" />
        <Link href="/discover" className="hover:text-amber-400 transition-colors">
          Catalog
        </Link>
        <ChevronRight className="w-3.5 h-3.5 text-slate-600" />
        <span className="text-slate-200">{product.category}</span>
        <ChevronRight className="w-3.5 h-3.5 text-slate-600" />
        <span className="text-slate-500 truncate max-w-[200px]">{product.title}</span>
      </nav>

      {/* Main Product Showcase Section */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start">
        {/* Product Media Column */}
        <div className="space-y-4">
          <div className="relative aspect-square w-full rounded-3xl overflow-hidden glass-card border border-slate-700/80 bg-slate-900 shadow-2xl">
            <Image
              src={imgError ? "/fallback-product.svg" : imageUrl}
              alt={product.title}
              fill
              priority
              sizes="(max-width: 1024px) 100vw, 50vw"
              className="object-cover"
              onError={() => setImgError(true)}
              unoptimized
            />
            <div className="absolute top-4 left-4 flex gap-2">
              <span className="px-3 py-1 rounded-full text-xs font-bold bg-amber-500 text-slate-950 shadow-md">
                {product.category}
              </span>
            </div>
          </div>

          {/* Quick Technical Specs Pill Grid */}
          <div className="grid grid-cols-3 gap-3 p-4 rounded-2xl glass-panel border border-slate-800 text-xs">
            <div>
              <span className="text-slate-500 block text-[10px] uppercase font-bold">Catalog Index</span>
              <strong className="text-white font-mono">#{product.item_idx}</strong>
            </div>
            <div>
              <span className="text-slate-500 block text-[10px] uppercase font-bold">Amazon ASIN</span>
              <strong className="text-white font-mono">{asin}</strong>
            </div>
            <div>
              <span className="text-slate-500 block text-[10px] uppercase font-bold">Manufacturer</span>
              <strong className="text-white">{product.brand || "Amazon Certified"}</strong>
            </div>
          </div>
        </div>

        {/* Product Information & Actions Column */}
        <div className="space-y-6">
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-xs font-medium text-amber-400">
              <Tag className="w-3.5 h-3.5" /> {product.brand} • Electronics
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold text-white leading-tight">
              {product.title}
            </h1>
          </div>

          {/* Price Bar */}
          <div className="p-4 rounded-2xl bg-slate-900/90 border border-slate-800 flex items-center justify-between">
            <div>
              <span className="text-xs text-slate-400 block">Verified Catalog Price</span>
              <div className="flex items-baseline gap-1.5">
                <span className="text-3xl font-extrabold text-white">
                  ${product.price.toFixed(2)}
                </span>
                <span className="text-xs text-emerald-400 font-semibold">In Stock • Prime Eligible</span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => handleFeedback("like")}
                className={`p-3 rounded-xl border transition-all ${
                  liked
                    ? "bg-rose-500 text-white border-rose-500 shadow-lg shadow-rose-500/25"
                    : "bg-slate-800 text-slate-300 border-slate-700 hover:text-rose-400 hover:bg-slate-750"
                }`}
                title="Save product to wishlist"
                aria-label="Wishlist toggle"
              >
                <Heart className={`w-5 h-5 ${liked ? "fill-white" : ""}`} />
              </button>
            </div>
          </div>

          {feedbackSaved && (
            <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-xs font-medium flex items-center gap-2 animate-in fade-in duration-150">
              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
              Interaction logged to session history for real-time recommendation updating.
            </div>
          )}

          {/* Product Features Description */}
          {product.description && (
            <div className="space-y-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                Product Description
              </h3>
              <p className="text-sm text-slate-300 leading-relaxed bg-slate-900/50 p-4 rounded-xl border border-slate-800/80">
                {product.description}
              </p>
            </div>
          )}

          {/* Technical Features & Attributes */}
          {product.features && (
            <div className="space-y-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                Key Features &amp; Specifications
              </h3>
              <p className="text-xs text-slate-400 leading-relaxed font-mono bg-slate-900/40 p-4 rounded-xl border border-slate-800/60 break-words">
                {product.features}
              </p>
            </div>
          )}

          {/* Action CTAs */}
          <div className="flex flex-col sm:flex-row gap-3 pt-2">
            <Link
              href={`/similar?item=${asin || product.item_idx}`}
              className="flex-1 flex items-center justify-center gap-2 py-3 px-6 rounded-xl bg-gradient-to-r from-amber-500 to-amber-600 hover:from-amber-400 hover:to-amber-500 text-slate-950 font-bold text-sm tracking-wide shadow-xl shadow-amber-500/20 transition-all hover:scale-[1.01]"
            >
              <Sparkles className="w-4 h-4 fill-slate-950" />
              Explore Similar Electronics
            </Link>

            <Link
              href={`/assistant`}
              className="flex items-center justify-center gap-2 py-3 px-5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold text-sm border border-slate-700 transition-colors"
            >
              Ask AI Assistant
            </Link>
          </div>
        </div>
      </div>

      {/* Similar Products Recommendation Section */}
      <section className="space-y-6 pt-10 border-t border-slate-800">
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-end gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold text-amber-400 uppercase tracking-wider mb-1">
              <Sparkles className="w-3.5 h-3.5" /> Item-to-Item Similarity Model
            </div>
            <h2 className="text-2xl font-bold text-white tracking-tight">
              Related &amp; Similar Products
            </h2>
            <p className="text-xs text-slate-400">
              Computed via 384-dimensional dense semantic embeddings and Item-CF co-occurrence patterns.
            </p>
          </div>

          {similarData && (
            <span className="text-xs font-mono text-slate-400">
              Strategy: <strong className="text-amber-300">{similarData.strategy}</strong> ({similarData.latency_ms} ms)
            </span>
          )}
        </div>

        {similarLoading ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
            {Array.from({ length: 4 }).map((_, i) => (
              <ProductCardSkeleton key={i} />
            ))}
          </div>
        ) : similarData && similarData.similar_items.length > 0 ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
            {similarData.similar_items.map((item) => (
              <ProductCard
                key={item.item_idx}
                product={item}
                onExplain={(it) => setSelectedExplainItem(it)}
              />
            ))}
          </div>
        ) : (
          <div className="p-8 text-center text-slate-400 glass-panel rounded-2xl text-xs">
            No similar products found in this category index.
          </div>
        )}
      </section>

      {/* Why This Rec Modal */}
      <ExplanationModal
        item={selectedExplainItem}
        onClose={() => setSelectedExplainItem(null)}
      />
    </div>
  );
}
