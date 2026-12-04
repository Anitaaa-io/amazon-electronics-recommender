// TypeScript interfaces representing the Canonical RecommendationEngine & FastAPI schemas

export interface CatalogProduct {
  item_idx: number;
  parent_asin: string;
  title: string;
  category: string;
  brand: string;
  price: number;
  description?: string;
  features?: string;
  content_text?: string;
  asin?: string;
}

export interface ContributingSignals {
  als_collaborative_score?: number;
  semantic_content_score?: number;
  popularity_score?: number;
  user_category_affinity?: boolean;
  [key: string]: unknown;
}

export interface RecommendedItem {
  item_idx: number;
  title: string;
  category: string;
  brand: string;
  price: number;
  explanation_text: string;
  primary_driver: string;
  contributing_signals: ContributingSignals;
  asin?: string;
}

export interface RecommendationResponse {
  user_id: string;
  user_idx?: number | null;
  is_cold_user: boolean;
  strategy: string;
  count: number;
  recommendations: RecommendedItem[];
  latency_ms: number;
}

export interface SimilarItemsResponse {
  item_id: string;
  item_idx?: number;
  is_cold_item: boolean;
  strategy: string;
  count: number;
  similar_items: RecommendedItem[];
  latency_ms: number;
}

export interface TrendingResponse {
  preferred_categories: string[];
  strategy: string;
  count: number;
  recommendations: RecommendedItem[];
  latency_ms: number;
}

export interface CategoryCount {
  category: string;
  count: number;
}

export interface SampleUser {
  user_id: string;
  user_idx: number | null;
  is_cold: boolean;
  interactions_count: number;
  top_category: string;
  label: string;
}

export interface UserProfile {
  user_id: string;
  user_idx?: number;
  is_known_user: boolean;
  history_count: number;
  top_category: string | null;
  recent_positive_interactions?: Partial<CatalogProduct>[];
}

export interface ParsedChatIntent {
  query_text: string;
  matched_categories: string[];
  max_price: number | null;
  raw_budget: number | null;
  currency: string;
  display_budget: string | null;
}

export interface ChatResponse {
  user_query: string;
  parsed_intent: ParsedChatIntent;
  response_text: string;
  items: RecommendedItem[];
  latency_ms: number;
}

export interface ProductsPageResponse {
  products: CatalogProduct[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface SystemHealth {
  status: string;
  engine_ready: boolean;
  total_catalog_items?: number;
  known_users?: number;
}

export type MetricRow = {
  Model: string;
  [metricName: string]: string | number;
};

export interface OfflineMetrics {
  title?: string;
  models_benchmarked?: string[];
  metrics_table?: MetricRow[];
  summary_csv?: string;
  comparison_plot?: string;
}
