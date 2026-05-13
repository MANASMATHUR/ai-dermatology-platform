# Requirements — AI Dermatology Backend

## Requirement 1 — Preserve Existing Work
WHEN modifying the codebase, THE SYSTEM SHALL preserve existing files, classes, APIs, folder structure, and progress unless a change is clearly necessary.

## Requirement 2 — AI Analysis Pipeline
WHEN a user uploads a facial image, THE SYSTEM SHALL process it through face detection, face mesh, skin segmentation, acne analysis, pigmentation analysis, texture analysis, redness analysis, aging analysis, skin tone calibration, and recommendation generation.

## Requirement 3 — JSON-safe Output
WHEN any AI module returns results, THE SYSTEM SHALL return JSON-safe dictionaries without NumPy arrays, tensors, or non-serializable objects.

## Requirement 4 — Medical Safety
WHEN generating analysis or recommendations, THE SYSTEM SHALL avoid clinical diagnosis language and label outputs as AI-estimated visual indicators.

## Requirement 5 — Production Quality
WHEN implementing any module, THE SYSTEM SHALL include type hints, structured logging, exception handling, input validation, and FastAPI compatibility.

## Requirement 6 — Existing Database Stack
WHEN adding backend integration, THE SYSTEM SHALL support MongoDB, Supabase, and Redis using environment variables and safe config loading.

## Requirement 7 — Model Flexibility
WHEN model files are unavailable, THE SYSTEM SHALL fail gracefully or use documented non-diagnostic visual heuristics only where appropriate, never fake predictions.
