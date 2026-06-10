# Results — SemEval-2014 ABSA benchmark (zero-shot, seed 42)

N = 1011 sentences, 1758 gold aspect-polarity pairs (conflict class excluded).
Models: facebook/bart-large-mnli (NLI); distilbert-base-uncased-finetuned-sst-2-english (B1/B2).

| System | Aspect coverage | Mismatch | Per-aspect macro-F1 | ILI |
|--------|-----------------|----------|---------------------|-----|
| B1: Document sentiment    | 1.00 | 0.31 | 0.48 | 0.13 |
| B2: Keyphrase + sentiment | 0.96 | 0.34 | 0.47 | 0.13 |
| Zero-shot ABSA (ours)     | 1.00 | 0.24 | 0.64 | 0.00 |
