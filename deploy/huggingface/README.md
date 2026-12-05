---
title: Amazon Electronics Recommendation API
emoji: ⚡
colorFrom: indigo
colorTo: amber
sdk: docker
app_port: 7860
pinned: false
---

# Amazon Electronics Recommendation Engine API

FastAPI production backend serving hybrid ALS + Item-CF + Dense Semantic recommendations, MMR diversity reranking, factual explainability, and natural language shopping assistant endpoints.

## Required Space Variables / Secrets

- `HF_ARTIFACT_REPO`: Hugging Face Hub dataset repo containing `models/` and `data/metadata/` (e.g., `Anitaaa-io/amazon-electronics-recommender-artifacts`)
- `HF_ARTIFACT_REPO_TYPE`: `dataset`
- `CORS_ORIGINS`: Comma-separated Vercel frontend origin(s), e.g., `https://your-app.vercel.app`
- `FEEDBACK_DB_PATH`: `/app/data/persistent/user_feedback.db`
- `LOG_LEVEL`: `INFO`
- *(Optional Secret if artifact repo is private)* `HF_TOKEN`: Read-only Hugging Face token
