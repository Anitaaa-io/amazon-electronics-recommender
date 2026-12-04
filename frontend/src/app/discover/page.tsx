"use client";

import { useEffect, useState, useCallback, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import {
  Search,
  ChevronLeft,
  ChevronRight,
  RotateCcw,
  Tag,
} from "lucide-react";
import { api } from "@/lib/api";
import { CategoryCount, ProductsPageResponse } from "@/types/api";
import ProductCard from "@/components/ProductCard";
import { ProductGridSkeleton } from "@/components/LoadingSkeleton";
import ErrorAlert from "@/components/ErrorAlert";
import EmptyState from "@/components/EmptyState";

function DiscoverContent() {
  const searchParams = useSearchParams();

  // Search & Filter States
  const [query, setQuery] = useState(searchParams.get("query") || "");
  const [debouncedQuery, setDebouncedQuery] = useState(searchParams.get("query") || "");
  const [selectedCategory, setSelectedCategory] = useState(searchParams.get("category") || "All");
  const [sortBy, setSortBy] = useState(searchParams.get("sort") || "popular");
  const [minPrice, setMinPrice] = useState<string>(searchParams.get("min_price") || "");
  const [maxPrice, setMaxPrice] = useState<string>(searchParams.get("max_price") || "");
  const [debouncedMinPrice, setDebouncedMinPrice] = useState<string>(searchParams.get("min_price") || "");
  const [debouncedMaxPrice, setDebouncedMaxPrice] = useState<string>(searchParams.get("max_price") || "");
  const [page, setPage] = useState<number>(parseInt(searchParams.get("page") || "1", 10));

  // Data States
  const [categories, setCategories] = useState<CategoryCount[]>([]);
  const [pageData, setPageData] = useState<ProductsPageResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Debounce text & price inputs so typing doesn't scan 368k catalog per keystroke
  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedQuery(query);
      setDebouncedMinPrice(minPrice);
      setDebouncedMaxPrice(maxPrice);
    }, 300);
    return () => clearTimeout(timer);
  }, [query, minPrice, maxPrice]);

  // Load Categories once
  useEffect(() => {
    api
      .getCategories()
      .then((cats) => setCategories(cats))
      .catch((e) => console.error("Failed to load categories:", e));
  }, []);

  // Fetch Products based on current filters
  const loadProducts = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const minP = debouncedMinPrice ? parseFloat(debouncedMinPrice) : undefined;
      const maxP = debouncedMaxPrice ? parseFloat(debouncedMaxPrice) : undefined;

      const res = await api.getProducts({
        query: debouncedQuery.trim() || undefined,
        category: selectedCategory !== "All" ? selectedCategory : undefined,
        sortBy,
        minPrice: minP,
        maxPrice: maxP,
        page,
        pageSize: 12,
      });
      setPageData(res);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Error fetching products catalog.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }, [debouncedQuery, selectedCategory, sortBy, debouncedMinPrice, debouncedMaxPrice, page]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      await Promise.resolve();
      if (cancelled) return;
      setLoading(true);
      setError(null);
      try {
        const minP = debouncedMinPrice ? parseFloat(debouncedMinPrice) : undefined;
        const maxP = debouncedMaxPrice ? parseFloat(debouncedMaxPrice) : undefined;
        const res = await api.getProducts({
          query: debouncedQuery.trim() || undefined,
          category: selectedCategory !== "All" ? selectedCategory : undefined,
          sortBy,
          minPrice: minP,
          maxPrice: maxP,
          page,
          pageSize: 12,
        });
        if (!cancelled) setPageData(res);
      } catch (err: unknown) {
        if (!cancelled) {
          const message = err instanceof Error ? err.message : "Error fetching products catalog.";
          setError(message);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [debouncedQuery, selectedCategory, sortBy, debouncedMinPrice, debouncedMaxPrice, page]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setDebouncedQuery(query);
    setDebouncedMinPrice(minPrice);
    setDebouncedMaxPrice(maxPrice);
    setPage(1);
  };

  const handleResetFilters = () => {
    setQuery("");
    setDebouncedQuery("");
    setSelectedCategory("All");
    setSortBy("popular");
    setMinPrice("");
    setMaxPrice("");
    setDebouncedMinPrice("");
    setDebouncedMaxPrice("");
    setPage(1);
  };

  return (
    <div className="space-y-8">
      {/* Search and Filters Bar */}
      <div className="p-5 rounded-2xl glass-panel border border-slate-800 space-y-4">
        {/* Search bar row */}
        <form onSubmit={handleSearchSubmit} className="flex gap-2">
          <div className="relative flex-1">
            <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search by keywords (e.g. Sony noise canceling, 4K monitor, mechanical keyboard)..."
              className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-slate-900/90 border border-slate-700/80 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-amber-400 transition-colors"
            />
          </div>
          <button
            type="submit"
            className="px-6 py-2.5 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-xs uppercase tracking-wider transition-colors shadow-lg shadow-amber-500/20"
          >
            Search
          </button>
        </form>

        {/* Filter controls row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3 pt-2 border-t border-slate-800/80">
          {/* Category Dropdown */}
          <div>
            <label className="block text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
              Category
            </label>
            <select
              value={selectedCategory}
              onChange={(e) => {
                setSelectedCategory(e.target.value);
                setPage(1);
              }}
              className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white focus:outline-none focus:border-amber-400"
            >
              <option value="All">All Categories ({categories.reduce((acc, c) => acc + c.count, 0)})</option>
              {categories.map((cat) => (
                <option key={cat.category} value={cat.category}>
                  {cat.category} ({cat.count})
                </option>
              ))}
            </select>
          </div>

          {/* Sort By */}
          <div>
            <label className="block text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
              Sort By
            </label>
            <select
              value={sortBy}
              onChange={(e) => {
                setSortBy(e.target.value);
                setPage(1);
              }}
              className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white focus:outline-none focus:border-amber-400"
            >
              <option value="popular">Popular / Recommended Order</option>
              <option value="price_asc">Price: Low to High</option>
              <option value="price_desc">Price: High to Low</option>
              <option value="title">Alphabetical (A - Z)</option>
            </select>
          </div>

          {/* Price Range */}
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
                className="w-full px-2.5 py-2 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white focus:outline-none focus:border-amber-400"
              />
              <span className="text-slate-500 text-xs">-</span>
              <input
                type="number"
                min="0"
                placeholder="Max"
                value={maxPrice}
                onChange={(e) => setMaxPrice(e.target.value)}
                className="w-full px-2.5 py-2 rounded-xl bg-slate-900 border border-slate-700/80 text-xs text-white focus:outline-none focus:border-amber-400"
              />
            </div>
          </div>

          {/* Reset Action */}
          <div className="flex items-end">
            <button
              onClick={handleResetFilters}
              className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 font-medium transition-colors border border-slate-700"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset All Filters
            </button>
          </div>
        </div>

        {/* Category Pills shortcut */}
        <div className="flex gap-2 overflow-x-auto pb-1 pt-1 no-scrollbar">
          <button
            onClick={() => {
              setSelectedCategory("All");
              setPage(1);
            }}
            className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition-colors ${selectedCategory === "All"
                ? "bg-amber-500 text-slate-950 font-bold"
                : "bg-slate-800/80 text-slate-300 hover:bg-slate-700"
              }`}
          >
            All Categories
          </button>
          {categories.map((c) => (
            <button
              key={c.category}
              onClick={() => {
                setSelectedCategory(c.category);
                setPage(1);
              }}
              className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition-colors ${selectedCategory === c.category
                  ? "bg-amber-500 text-slate-950 font-bold"
                  : "bg-slate-800/80 text-slate-300 hover:bg-slate-700"
                }`}
            >
              {c.category}
            </button>
          ))}
        </div>
      </div>

      {/* Results Header */}
      {pageData && (
        <div className="flex items-center justify-between text-xs text-slate-400 px-1">
          <p>
            Showing{" "}
            <strong className="text-white">
              {pageData.total > 0 ? (page - 1) * pageData.page_size + 1 : 0}
            </strong>{" "}
            to{" "}
            <strong className="text-white">
              {Math.min(page * pageData.page_size, pageData.total)}
            </strong>{" "}
            of <strong className="text-amber-400">{pageData.total.toLocaleString()}</strong> items
          </p>
          <p>
            Page <strong className="text-white">{pageData.page}</strong> of{" "}
            <strong className="text-white">{pageData.total_pages}</strong>
          </p>
        </div>
      )}

      {/* Products Content State */}
      {error && <ErrorAlert message={error} onRetry={loadProducts} />}

      {loading ? (
        <ProductGridSkeleton count={12} />
      ) : pageData && pageData.products.length > 0 ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
          {pageData.products.map((product) => (
            <ProductCard key={product.item_idx} product={product} />
          ))}
        </div>
      ) : (
        !error && <EmptyState onReset={handleResetFilters} />
      )}

      {/* Pagination Controls */}
      {pageData && pageData.total_pages > 1 && (
        <div className="flex items-center justify-center gap-2 pt-6">
          <button
            onClick={() => {
              setPage((p) => Math.max(1, p - 1));
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
            disabled={page <= 1}
            className="flex items-center gap-1 px-4 py-2 rounded-xl bg-slate-900 border border-slate-800 text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-40 disabled:hover:bg-slate-900 transition-colors"
          >
            <ChevronLeft className="w-4 h-4" /> Previous
          </button>

          <span className="px-4 py-2 text-xs font-medium text-slate-400">
            Page {page} of {pageData.total_pages}
          </span>

          <button
            onClick={() => {
              setPage((p) => Math.min(pageData.total_pages, p + 1));
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
            disabled={page >= pageData.total_pages}
            className="flex items-center gap-1 px-4 py-2 rounded-xl bg-slate-900 border border-slate-800 text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-40 disabled:hover:bg-slate-900 transition-colors"
          >
            Next <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </div>
  );
}

export default function DiscoverPage() {
  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      {/* Header */}
      <div className="space-y-2">
        <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-slate-900 border border-slate-800 text-xs font-semibold text-amber-400">
          <Tag className="w-3.5 h-3.5" /> Verified Amazon Electronics Catalog
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold text-white tracking-tight">
          Discover Electronics
        </h1>
        <p className="text-sm text-slate-400 max-w-2xl">
          Browse verified electronics with real metadata, prices, features, and specs from the 368k+ product catalog.
        </p>
      </div>

      <Suspense fallback={<ProductGridSkeleton count={12} />}>
        <DiscoverContent />
      </Suspense>
    </div>
  );
}
