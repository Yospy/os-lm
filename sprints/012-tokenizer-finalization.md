# Sprint 012: Tokenizer Finalization

## Scope
Train and freeze tokenizer on real corpus.

## Tasks
1. Generate training corpus text from dataset.
2. Train SentencePiece unigram + byte fallback.
3. Validate command/path symbol behavior.

## Verification
- `.model` and `.vocab` artifacts exist.
- Token robustness tests pass.
