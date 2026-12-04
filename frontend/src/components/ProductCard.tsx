"use client";

import { useState } from "react";
import Link from "next/link";
import Image from "next/image";
import { Sparkles, Heart, Eye } from "lucide-react";
import { CatalogProduct, RecommendedItem } from "@/types/api";
import { getProductImage } from "@/lib/images";
import { api } from "@/lib/api";

interface ProductCardProps {
  product: CatalogProduct | RecommendedItem;
  userId?: string | number;
  onExplain?: (item: RecommendedItem) => void;
  showRank?: number;
}

export default function ProductCard({
  product,
  userId,
  onExplain,
  showRank,
}: ProductCardProps) {
  const [liked, setLiked] = useState(false);
  const [imgError, setImgError] = useState(false);

  // Distinguish whether product is a RecommendedItem with signals
  const isRecommendation = "explanation_text" in product && Boolean(product.explanation_text);
  const recommendedItem = isRecommendation ? (product as RecommendedItem) : null;

  const itemIdx = product.item_idx;
  const asin = ("parent_asin" in product ? product.parent_asin : (product as RecommendedItem).asin) || `ITEM-${itemIdx}`;
  const imageUrl = getProductImage(itemIdx, product.category, product.title);

  // Score extraction if present
  const score = recommendedItem?.contributing_signals?.als_collaborative_score ??
    recommendedItem?.contributing_signals?.semantic_content_score ??
    recommendedItem?.contributing_signals?.popularity_score;

  const handleLike = async (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const newLiked = !liked;
    setLiked(newLiked);
    try {
      await api.postFeedback(userId ?? "SESSION_USER", itemIdx, newLiked ? "like" : "unlike");
    } catch {
      // Non-blocking feedback
    }
  };

  return (
    <div className="group glass-card rounded-2xl overflow-hidden flex flex-col h-full relative">
      {/* Top badges bar */}
      <div className="relative aspect-[4/3] w-full overflow-hidden bg-slate-900">
        <Image
          src={imgError ? "/fallback-product.svg" : imageUrl}
          alt={product.title}
          fill
          sizes="(max-width: 640px) 100vw, (max-width: 1024px) 50vw, 25vw"
          className="object-cover group-hover:scale-105 transition-transform duration-300"
          onError={() => setImgError(true)}
          unoptimized
        />

        {/* Gradient overlay */}
        <div className="absolute inset-0 bg-gradient-to-t from-slate-950 via-slate-950/20 to-transparent" />

        {/* Rank Badge if specified */}
        {showRank !== undefined && (
          <div className="absolute top-3 left-3 px-2 py-0.5 rounded-md text-xs font-bold bg-amber-500 text-slate-950 shadow-md">
            #{showRank}
          </div>
        )}

        {/* Category Pill */}
        <div className="absolute bottom-3 left-3 flex flex-wrap gap-1.5 items-center">
          <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-slate-900/90 text-amber-300 border border-slate-700/80 backdrop-blur-md">
            {product.category}
          </span>
          <span className="text-[10px] font-medium px-1.5 py-0.5 rounded-full bg-slate-800/80 text-slate-300 border border-slate-700 backdrop-blur-md">
            {product.brand}
          </span>
        </div>

        {/* Like Button */}
        <button
          onClick={handleLike}
          className={`absolute top-3 right-3 p-2 rounded-full backdrop-blur-md transition-colors ${
            liked
              ? "bg-rose-500 text-white shadow-lg shadow-rose-500/30"
              : "bg-slate-900/70 text-slate-300 hover:text-rose-400 hover:bg-slate-900"
          }`}
          title={liked ? "Saved to wishlist" : "Save item"}
          aria-label="Wishlist toggle"
        >
          <Heart className={`w-4 h-4 ${liked ? "fill-white" : ""}`} />
        </button>

        {/* Primary Driver Pill on top of image if recommended */}
        {recommendedItem?.primary_driver && (
          <div className="absolute top-3 right-12 px-2 py-0.5 rounded-md text-[10px] font-semibold bg-blue-500/80 text-white backdrop-blur-md shadow">
            {recommendedItem.primary_driver}
          </div>
        )}
      </div>

      {/* Card Body */}
      <div className="p-4 flex flex-col flex-1 justify-between gap-3">
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span className="font-mono text-[11px] text-slate-400">
              ASIN: <span className="text-slate-300">{asin}</span>
            </span>
            <span className="text-xs font-semibold text-slate-400">
              ID #{itemIdx}
            </span>
          </div>

          <Link href={`/product/${asin || itemIdx}`}>
            <h3 className="text-sm font-semibold text-slate-100 hover:text-amber-400 transition-colors line-clamp-2 leading-snug">
              {product.title}
            </h3>
          </Link>

          {/* Model Explanation Reason if available */}
          {recommendedItem?.explanation_text && (
            <div className="p-2.5 rounded-lg bg-amber-500/10 border border-amber-500/20 text-[11px] text-amber-200/90 leading-relaxed">
              <span className="font-semibold text-amber-300 flex items-center gap-1 mb-0.5">
                <Sparkles className="w-3 h-3 text-amber-400 inline" /> Why recommended:
              </span>
              <p className="line-clamp-2">{recommendedItem.explanation_text}</p>
            </div>
          )}
        </div>

        {/* Pricing and Action Footer */}
        <div className="pt-2 border-t border-slate-800/80 space-y-2.5">
          <div className="flex items-center justify-between">
            <div className="flex items-baseline gap-1">
              <span className="text-lg font-bold text-white tracking-tight">
                ${product.price ? product.price.toFixed(2) : "0.00"}
              </span>
              <span className="text-[11px] text-emerald-400 font-medium">Free Delivery</span>
            </div>

            {typeof score === "number" && score > 0 && (
              <span className="text-[11px] font-mono font-medium px-2 py-0.5 rounded bg-slate-800 text-blue-300 border border-slate-700">
                Score: {score.toFixed(2)}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5 pt-1">
            <Link
              href={`/product/${asin || itemIdx}`}
              className="flex-1 flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-lg bg-slate-800 hover:bg-amber-500 hover:text-slate-950 text-xs font-medium text-slate-200 transition-all"
            >
              <Eye className="w-3.5 h-3.5" />
              Details
            </Link>

            <Link
              href={`/similar?item=${asin || itemIdx}`}
              className="flex items-center justify-center py-1.5 px-2.5 rounded-lg bg-slate-800/70 hover:bg-slate-700 text-xs text-slate-300 transition-colors"
              title="Find similar items"
            >
              Similar
            </Link>

            {isRecommendation && onExplain && (
              <button
                onClick={() => onExplain(recommendedItem!)}
                className="flex items-center justify-center py-1.5 px-2.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/30 text-amber-300 border border-amber-500/30 text-xs font-medium transition-colors"
                title="View model signals and explainability"
              >
                Why?
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
