export function ProductCardSkeleton() {
  return (
    <div className="glass-card rounded-2xl overflow-hidden flex flex-col h-full animate-pulse border border-slate-800">
      <div className="aspect-[4/3] w-full bg-slate-800" />
      <div className="p-4 space-y-3 flex-1 flex flex-col justify-between">
        <div className="space-y-2">
          <div className="flex justify-between">
            <div className="h-3 w-16 bg-slate-800 rounded" />
            <div className="h-3 w-12 bg-slate-800 rounded" />
          </div>
          <div className="h-4 w-5/6 bg-slate-800 rounded" />
          <div className="h-4 w-3/4 bg-slate-800 rounded" />
          <div className="h-10 w-full bg-slate-800/60 rounded-lg mt-2" />
        </div>
        <div className="pt-2 border-t border-slate-800/80 flex justify-between items-center">
          <div className="h-6 w-16 bg-slate-800 rounded" />
          <div className="h-7 w-24 bg-slate-800 rounded-lg" />
        </div>
      </div>
    </div>
  );
}

export function ProductGridSkeleton({ count = 8 }: { count?: number }) {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
      {Array.from({ length: count }).map((_, i) => (
        <ProductCardSkeleton key={i} />
      ))}
    </div>
  );
}

export function ProductDetailSkeleton() {
  return (
    <div className="max-w-7xl mx-auto px-4 py-8 animate-pulse space-y-8">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
        <div className="aspect-square bg-slate-800 rounded-2xl" />
        <div className="space-y-4">
          <div className="h-4 w-28 bg-slate-800 rounded" />
          <div className="h-8 w-3/4 bg-slate-800 rounded" />
          <div className="h-6 w-20 bg-slate-800 rounded" />
          <div className="h-24 w-full bg-slate-800 rounded-xl" />
          <div className="h-12 w-48 bg-slate-800 rounded-xl" />
        </div>
      </div>
    </div>
  );
}
