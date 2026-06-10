# Zero-Shot ABSA for Automotive Consumer Complaints (SIT330 HD Task 2.3)

Code and results for the paper *"Aspect-Level Feedback Mining in Automotive Consumer
Complaints: A Zero-Shot Approach to Reducing Information Loss in Sentiment Analysis"*
by Ayaan Ali (s223975455), Deakin University.

All systems are **zero-shot** (no fine-tuning).

## Systems
| ID | System | Model |
|----|--------|-------|
| ABSA (ours) | NLI per-aspect polarity | `facebook/bart-large-mnli` |
| B1 | Document-level sentiment | `distilbert-base-uncased-finetuned-sst-2-english` |
| B2 | YAKE keyphrase + document sentiment | `yake` + the B1 model |

## Data
SemEval-2014 Task 4 gold test sets (laptop + restaurant), which provide gold aspect
terms **and** polarities. `hd_experiment.py` downloads them automatically from a public
mirror. The `conflict` class is excluded (3-way pos/neu/neg task), leaving 1,011
sentences and 1,758 aspect-polarity pairs.

## Run (Google Colab, T4 GPU recommended)
```bash
pip install -r requirements.txt
python hd_experiment.py
```
Seed is fixed at 42. The script prints Table 1 and a set of error examples.

## Results
See `results.md` for the Table 1 produced by this script.

## Notes
- DistilBERT-SST-2 is binary (no neutral); this is a limitation of the document
  baseline and is discussed in the paper.
- The fixed automotive aspect schema (Stage 1) targets deployment on unlabelled NHTSA
  complaints; quantitative in-domain evaluation is left as future work.
