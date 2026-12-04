# Amazon Electronics Recommendation System (RecommendAI)

An end-to-end machine learning recommendation system built on **15,473,536 Amazon Electronics interactions** across **368,228 products** and **1,641,026 users** (99.997% sparsity). It pairs a multi-stage FastAPI inference backend with a Next.js 16 web frontend and a separate Streamlit analytics dashboard.

---

## Features

- **Personalized Recommendations (`GET /recommend/{user_id}`, `POST /recommend`)**: Multi-channel candidate retrieval (Implicit ALS latent factors, sparse Item-Item CF, `all-MiniLM-L6-v2` dense embeddings, and category-stratified popularity), feature-engineered logistic ranking, category/price filtering, and Maximal Marginal Relevance (MMR) diversity & novelty reranking.
- **Cold-Start Handling**: Stratified category popularity round-robin recommendations for new/unknown users and text-embedding semantic search for uncataloged item queries.
- **Item-to-Item Similarity (`GET /similar/{item_id}`)**: Cosine similarity over 384-dimensional product embeddings with category filtering.
- **Trending & Catalog Discovery (`GET /trending`, `GET /products`, `GET /product/{item_id}`, `GET /categories`)**: Browse, search, filter by category/brand/price, sort, and paginate across 7 electronics categories.
- **Factually Grounded Explainability (`GET /explanation/{user_id}/{item_id}`)**: Exposes contributing ALS collaborative, semantic similarity, popularity, and user-category affinity signals alongside human-readable rationales.
- **AI Shopping Assistant (`POST /chat`)**: Parses natural language queries for USD (`$`) and INR (`₹` / `Rs` / `INR`) budgets and category keywords, retrieving matching catalog products without fabricated items.
- **Live Feedback Persistence (`POST /feedback`)**: Records user interaction events (`like`, `unlike`, `click`, `bookmark`, `rate`) and optional star ratings to SQLite.
- **Separate ML Analytics Dashboard ([app.py](app.py))**: 9-page Streamlit interface for interactive evaluation inspection and offline benchmark visualization.

---

## Tech Stack

- **Backend & ML Inference**: Python 3.11+, FastAPI, Uvicorn, Pydantic, Pandas, NumPy, SciPy, scikit-learn, Sentence-Transformers (`all-MiniLM-L6-v2`), PyTorch (CPU), PyArrow, SQLite
- **Offline ALS Training**: `implicit`
- **Customer Frontend (`frontend/`)**: Next.js 16, React 19, TypeScript, Tailwind CSS v4, Lucide React
- **ML Evaluation UI**: Streamlit, Plotly, Matplotlib
- **Containers**: Docker, Docker Compose

---

## Repository Structure

```text
amazon-electronics-recommender/
├── api.py                   # FastAPI application entrypoint
├── app.py                   # Separate Streamlit ML analytics dashboard
├── Dockerfile               # Production FastAPI container
├── docker-compose.yml       # Coordinated API, Next.js frontend, and optional analytics profile
├── requirements.txt         # Full Python dependencies (API + training + Streamlit)
├── requirements-api.txt     # Lean FastAPI inference dependencies
├── .env.example             # Backend environment variable template
├── frontend/                # Next.js 16 web application
│   ├── Dockerfile
│   ├── .env.example
│   └── src/
├── models/                  # Trained lightweight artifacts (large .npy files excluded via .gitignore)
├── reports/                 # Offline evaluation JSON reports and charts
├── src/
│   ├── api/                 # FastAPI router, dependencies, middlewares, and route handlers
│   ├── data/                # Ingestion, cleaning, inspection, and metadata generation
│   ├── eda/                 # Exploratory data analysis
│   ├── evaluation/          # Chronological splitting, IR metrics, and benchmark matrix
│   ├── features/            # SQLite FeedbackManager
│   ├── models/              # Popularity, CF, TF-IDF, NLP, embeddings, ranking, cold-start, MMR, explainer
│   ├── retrieval/           # Multi-channel FastCandidateRetriever
│   ├── schemas/             # Pydantic request/response schemas
│   ├── services/            # RecommendationService singleton
│   ├── config.py            # Environment & path configuration
│   ├── conversational.py    # ConversationalAgent intent/budget parser
│   └── recommendation_engine.py
└── tests/                   # Pytest integration suite
```

---

## Data & Model Artifact Generation

Large local data files (`/data/`) and binary model arrays over 50 MB (`models/cf/*.npy`, `models/embeddings/*.npy`) are excluded from Git via `.gitignore`. To reproduce the dataset and regenerate all artifacts locally:

1. **Provide the raw interactions CSV** with columns `user_id`, `parent_asin`, `rating`, `timestamp` at `data/raw/Electronics.csv` (or set `RAW_DATA_PATH`).
2. **Run ingestion, cleaning, and index mapping**:
   ```bash
   python -m src.data.ingestion_cleaning
   ```
3. **Generate catalog metadata (`data/metadata/product_catalog.parquet`)**:
   ```bash
   python -m src.data.product_metadata
   ```
4. **Create chronological 80% / 10% / 10% splits (`train.parquet`, `val.parquet`, `test.parquet`)**:
   ```bash
   python -m src.evaluation.splits
   ```
5. **Train and evaluate models**:
   ```bash
   python -m src.models.popularity
   python -m src.models.collaborative_filtering   # requires `implicit`
   python -m src.models.content_tfidf
   python -m src.models.nlp_features
   python -m src.models.embeddings
   python -m src.models.ranking
   python -m src.models.diversity_novelty
   python -m src.evaluation.benchmark_comparison
   ```

> **Note**: Serving [api.py](api.py) requires the generated `data/metadata/` files (`product_catalog.parquet`, `user_mapping.parquet`, `item_mapping.parquet`, and optionally `precomputed_features.pkl`) alongside the `models/` artifacts.

---

## Running Locally

### 1. Backend (FastAPI)

```bash
python -m pip install -r requirements-api.txt
cp .env.example .env
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

- Health check: `http://127.0.0.1:8000/health`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### 2. Frontend (Next.js)

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

- Web UI: `http://localhost:3000`
- Production build: `npm run build && npm run start`

### 3. Streamlit Analytics Dashboard (Optional)

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

- Dashboard UI: `http://localhost:8501`

### 4. Docker Compose

```bash
# Run FastAPI + Next.js frontend
docker compose up --build

# Include the optional Streamlit analytics dashboard
docker compose --profile analytics up --build
```

---

## Testing

```bash
# Backend integration tests
python -m pytest tests/ -v

# Frontend lint & production build
cd frontend
npm run lint
npm run build
```

---

## Offline Benchmark Results (Test Split)

Values recorded in [reports/phase16_final_evaluation_matrix.json](reports/phase16_final_evaluation_matrix.json):

| Model | NDCG@10 | HitRate@10 | Precision@10 | Recall@10 | MRR@10 | Coverage@10 | Intra-List Diversity@10 | Novelty (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularity | 0.0010 | 0.0058 | 0.0006 | 0.0022 | 0.0011 | 0.00004 | 0.3240 | 19.1317 |
| Item-Item CF | 0.0012 | 0.0033 | 0.0003 | 0.0019 | 0.0013 | 0.0151 | 0.3240 | 19.1317 |
| ALS Matrix Factorization | 0.0014 | 0.0053 | 0.0005 | 0.0023 | 0.0018 | 0.0015 | 0.3240 | 19.1317 |
| Content TF-IDF | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0669 | 0.3240 | 19.1317 |
| Semantic Embeddings | 0.0000 | 0.0004 | 0.0000 | 0.0000 | 0.0001 | 0.0657 | 0.3240 | 19.1317 |
| Hybrid Engine | 0.0008 | 0.0037 | 0.0004 | 0.0016 | 0.0010 | 0.0282 | 0.3240 | 19.1317 |
| Personalized Ranking | 0.0003 | 0.0017 | 0.0002 | 0.0005 | 0.0006 | 0.0497 | 0.3240 | 19.1317 |
| Personalized Ranking + MMR Diversity | 0.0042 | 0.0070 | 0.0007 | 0.0044 | 0.0053 | 0.0171 | 0.3865 | 18.4291 |
