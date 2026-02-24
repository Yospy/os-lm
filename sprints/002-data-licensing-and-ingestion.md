# Sprint 002: Data Licensing and Ingestion

## Scope
Implement license-gated ingestion and dataset build pipeline.

## Assumptions
- Only permissive/open licensed text is accepted.
- Initial corpus is local file based.

## Architectural Decisions
- Source manifest in `data/sources.yaml`.
- Normalization and dedupe run before split.

## Tasks
1. Implement license allowlist checks.
2. Implement ingestion and normalization.
3. Implement dataset build with deterministic split.
4. Add tests for rejection, dedupe, and split determinism.

## Risks
- Ambiguous license strings.
- Mixed file formats.

## Verification Strategy
- Unit tests for all policy branches.
- Validate generated split counts and reproducibility.
