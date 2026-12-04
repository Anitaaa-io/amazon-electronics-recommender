// API Client for the FastAPI Recommendation Engine Service

import {
  CatalogProduct,
  CategoryCount,
  ChatResponse,
  ProductsPageResponse,
  RecommendationResponse,
  RecommendedItem,
  SampleUser,
  SimilarItemsResponse,
  SystemHealth,
  TrendingResponse,
  UserProfile,
  OfflineMetrics,
} from "@/types/api";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

class ApiClientError extends Error {
  status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
  }
}

async function fetchFromApi<T>(
  endpoint: string,
  options?: RequestInit
): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  try {
    const res = await fetch(url, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options?.headers || {}),
      },
      cache: "no-store",
    });

    if (!res.ok) {
      let errorDetail = `HTTP ${res.status}: ${res.statusText}`;
      try {
        const errorJson = await res.json();
        if (errorJson.detail) {
          errorDetail = typeof errorJson.detail === "string" ? errorJson.detail : JSON.stringify(errorJson.detail);
        }
      } catch {
        // Fallback to generic message
      }
      throw new ApiClientError(errorDetail, res.status);
    }

    return (await res.json()) as T;
  } catch (err: unknown) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    const message = err instanceof Error ? err.message : "Network error connecting to Recommendation API";
    throw new ApiClientError(
      `Failed to connect to recommendation service at ${API_BASE_URL}. Ensure the FastAPI server is running. (${message})`
    );
  }
}

export const api = {
  async getHealth(): Promise<SystemHealth> {
    return fetchFromApi<SystemHealth>("/health");
  },

  async getSampleUsers(): Promise<SampleUser[]> {
    return fetchFromApi<SampleUser[]>("/sample-users");
  },

  async getCategories(): Promise<CategoryCount[]> {
    return fetchFromApi<CategoryCount[]>("/categories");
  },

  async getTrending(category?: string, topK: number = 12): Promise<TrendingResponse> {
    const params = new URLSearchParams();
    if (category && category !== "All") params.append("category", category);
    params.append("top_k", topK.toString());
    return fetchFromApi<TrendingResponse>(`/trending?${params.toString()}`);
  },

  async getRecommendations(
    userId: string | number,
    params?: {
      topK?: number;
      enableDiversity?: boolean;
      category?: string;
      minPrice?: number;
      maxPrice?: number;
    }
  ): Promise<RecommendationResponse> {
    const q = new URLSearchParams();
    if (params?.topK) q.append("top_k", params.topK.toString());
    if (params?.enableDiversity !== undefined) q.append("enable_diversity", String(params.enableDiversity));
    if (params?.category && params.category !== "All") q.append("category", params.category);
    if (params?.minPrice !== undefined && params.minPrice > 0) q.append("min_price", params.minPrice.toString());
    if (params?.maxPrice !== undefined && params.maxPrice > 0) q.append("max_price", params.maxPrice.toString());

    const qs = q.toString() ? `?${q.toString()}` : "";
    return fetchFromApi<RecommendationResponse>(`/recommend/${encodeURIComponent(userId)}${qs}`);
  },

  async getSimilarItems(
    itemId: string | number,
    topK: number = 10,
    category?: string
  ): Promise<SimilarItemsResponse> {
    const params = new URLSearchParams();
    params.append("top_k", topK.toString());
    if (category && category !== "All") params.append("category", category);
    return fetchFromApi<SimilarItemsResponse>(`/similar/${encodeURIComponent(itemId)}?${params.toString()}`);
  },

  async getProductDetails(itemId: string | number): Promise<CatalogProduct> {
    return fetchFromApi<CatalogProduct>(`/product/${encodeURIComponent(itemId)}`);
  },

  async getUserProfile(userId: string | number): Promise<UserProfile> {
    return fetchFromApi<UserProfile>(`/user/${encodeURIComponent(userId)}`);
  },

  async getExplanation(
    userId: string | number,
    itemId: string | number
  ): Promise<RecommendedItem> {
    return fetchFromApi<RecommendedItem>(
      `/explanation/${encodeURIComponent(userId)}/${encodeURIComponent(itemId)}`
    );
  },

  async chatWithAssistant(
    message: string,
    topK: number = 5,
    userId?: string | number
  ): Promise<ChatResponse> {
    return fetchFromApi<ChatResponse>("/chat", {
      method: "POST",
      body: JSON.stringify({
        message,
        top_k: topK,
        user_id: userId,
      }),
    });
  },

  async getProducts(params?: {
    query?: string;
    category?: string;
    brand?: string;
    minPrice?: number;
    maxPrice?: number;
    sortBy?: string;
    page?: number;
    pageSize?: number;
  }): Promise<ProductsPageResponse> {
    const q = new URLSearchParams();
    if (params?.query) q.append("query", params.query);
    if (params?.category && params.category !== "All") q.append("category", params.category);
    if (params?.brand && params.brand !== "All") q.append("brand", params.brand);
    if (params?.minPrice !== undefined && params.minPrice > 0) q.append("min_price", params.minPrice.toString());
    if (params?.maxPrice !== undefined && params.maxPrice > 0) q.append("max_price", params.maxPrice.toString());
    if (params?.sortBy) q.append("sort_by", params.sortBy);
    if (params?.page) q.append("page", params.page.toString());
    if (params?.pageSize) q.append("page_size", params.pageSize.toString());

    const qs = q.toString() ? `?${q.toString()}` : "";
    return fetchFromApi<ProductsPageResponse>(`/products${qs}`);
  },

  async getMetrics(): Promise<OfflineMetrics> {
    return fetchFromApi<OfflineMetrics>("/metrics");
  },

  async postFeedback(userId: string | number, itemIdx: number, action: string = "like") {
    return fetchFromApi<{ status: string }>("/feedback", {
      method: "POST",
      body: JSON.stringify({
        user_id: String(userId),
        item_idx: itemIdx,
        action,
      }),
    });
  },
};
