# Sprint 003: Tokenizer

## Scope
Train and validate Unigram SentencePiece tokenizer with byte fallback.

## Assumptions
- Corpus text exists from Sprint 002 outputs.

## Architectural Decisions
- 16k vocab size.
- Reserved special tokens for command and safety workflow.

## Tasks
1. Implement tokenizer trainer script.
2. Implement smoke encode/decode checks.
3. Add tests for shell/path token robustness.

## Risks
- SentencePiece availability mismatch.

## Verification Strategy
- Run tokenizer script on sample corpus.
- Run tokenizer tests.
