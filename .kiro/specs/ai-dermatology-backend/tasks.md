# Tasks — AI Dermatology Backend

## Phase 1 — Repo Safety
- [ ] Inspect current repository structure.
- [ ] Do not overwrite existing progress.
- [ ] Ensure `.env` is ignored and `.env.example` is safe.
- [ ] Remove any tracked `__pycache__` or `.pyc` files.
- [ ] Verify CI still passes.

## Phase 2 — Config Layer
- [ ] Add safe settings loader for MongoDB, Supabase, Redis, model paths, upload paths.
- [ ] Add health checks for Redis/Mongo/Supabase without exposing secrets.
- [ ] Add config tests.

## Phase 3 — Core AI Services
- [ ] Complete face detection service using MediaPipe with RetinaFace hook.
- [ ] Complete face mesh service using MediaPipe FaceMesh.
- [ ] Complete skin segmentation service with classical fallback and future SegFormer/SAM2 hooks.
- [ ] Complete acne module: detector, classifier, severity, heatmap, pipeline.
- [ ] Complete pigmentation module: pigmentation, melasma, PIH, UV indicators, pipeline.
- [ ] Complete redness module.
- [ ] Complete texture/oiliness/dryness module.
- [ ] Complete aging module.
- [ ] Complete skin tone/Fitzpatrick calibration module.

## Phase 4 — Unified Pipeline
- [ ] Create `SkinAnalysisPipeline`.
- [ ] Accept OpenCV/NumPy image input.
- [ ] Run all modules safely.
- [ ] Merge outputs into one JSON-safe report.
- [ ] Save overlay/heatmap metadata.
- [ ] Include confidence and explanations.

## Phase 5 — API Routes
- [ ] Add upload endpoint.
- [ ] Add `/api/v1/analyze/skin`.
- [ ] Add `/api/v1/health`.
- [ ] Add `/api/v1/models/status`.
- [ ] Add request/response schemas.

## Phase 6 — Storage
- [ ] Save analysis reports to MongoDB.
- [ ] Support Supabase storage for images/overlays.
- [ ] Cache job status/results in Redis.

## Phase 7 — Testing
- [ ] Add unit tests for each service.
- [ ] Add API tests.
- [ ] Add JSON serialization tests.
- [ ] Add CI-safe tests that do not require GPU/model files.

## Phase 8 — Documentation
- [ ] Update README with setup instructions.
- [ ] Document environment variables.
- [ ] Document API endpoints.
- [ ] Document model placement strategy.

