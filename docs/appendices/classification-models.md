# Classification Models

This appendix reviews open alternatives to Jev, a "decision model", and shows how they could help screen papers against our [selection criteria](../selection-criteria.md).

!!! note
    Facts about third-party models were checked on 3 December 2026 against model cards, repositories, preprints and news reports. This field changes quickly. We have **not yet run any of these models on our data**.

## What Is a Decision Model?

A decision model does not write text. You give it an input (the **state**) and a set of typed questions, and it returns a probability for each allowed answer. [Jev](https://www.datacamp.com/blog/system-one-models-jev), released by TypeSafe AI in September 2026, popularized the design and calls it a "System One" model. It has three question types:

| Type | What it returns | Example for this project |
|---|---|---|
| `noul` | Probability that the answer is yes | Does the abstract report overall survival? |
| `choice` | One option from a list you define, with a probability for each | Is median follow-up at least 5 years, shorter, or not stated? |
| `score` | A position on an ordered scale you describe | How clearly are the risk groups defined? |

Jev itself is a hosted service, and TypeSafe AI has not released its weights. Many open-weight models now follow the same design.

## Open Alternatives

| Model | Size | License | Maximum input (tokens) | Hardware |
|---|---|---|---|---|
| [Kev](https://github.com/jaredpalmer/kev) | 0.8B, 4B, 9B, 27B | Apache 2.0 | 8,192 (65,536 for 27B) | 0.8B runs on a 4 GB GPU or any Apple Silicon Mac; 4B on a 32 GB Mac or a server GPU; 27B needs an 80 GB GPU |
| [Laya](https://huggingface.co/convaiinnovations/laya) | 421M | Apache 2.0 | 512 (English); up to 8,192 (multilingual) | Runs on CPU |
| [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b-gguf) | 4B | Apache 2.0 | About 32,000 | GGUF files of 1.9 to 8.4 GB for llama.cpp, with CPU support |
| [Clef-flash](https://huggingface.co/Cloudflare/clef-flash) and [Clef](https://huggingface.co/Cloudflare/clef) | 9B, 27B | Apache 2.0 | 16,384 by default, configurable | Server GPU |
| [Mammoth-1](https://huggingface.co/baselabs/mammoth-1) | 27B | MIT and Apache 2.0 | 16,384 | One CUDA GPU |
| [Karpo Decision](https://i10x.ai/news/karpo-decision-31b-open-weight-decision-model) | 31B | Apache 2.0 | 32,768 | About 62.5 GB of GPU memory |

The Karpo Decision figures come from a news report, not its model card.

### Notes on Each Model

- **Kev** is built on Qwen models. Its server offers the same `/v1/systemone` endpoint as TypeSafe, so the TypeSafe Python SDK can point at a local server. It includes a fine-tuning script.
- **Laya** is built on ModernBERT and is small and fast. Its authors report 33 ms per request on a GPU and 193 to 464 ms on a CPU. Its [model card](https://huggingface.co/convaiinnovations/laya) says the base checkpoints are near chance on its main decision benchmark without fine-tuning.
- **H2O-Lightning-4B** comes in compressed (quantized) GGUF files, which need a llama.cpp build that supports decision models.
- **Clef** and **Clef-flash** come from Cloudflare. They accept images and video as well as text, which we do not need for abstracts.
- **Mammoth-1** and **Karpo Decision** report benchmark scores above Jev. None of those benchmarks tests medical abstract screening.

## How These Models Apply to This Project

### The Task

Our job is to decide whether a paper meets the [selection criteria](../selection-criteria.md), and if not, why. The current tools each cover part of this:

| Approach | Status | F1 on accepted papers | Explains a rejection? |
|---|---|---|---|
| Regex scorer (`src/prostate-cancer-scorer.py`) | In use | 0.581 | No, it gives one score |
| TF-IDF + logistic regression | Baseline | 0.727 | No |
| Fine-tuned [PubMedBERT](../pubmedbert.md) | Preferred, [planned](../workflow/fine-tune-pubmedbert.md) | Not yet measured | No, if trained on accept/reject labels |
| Decision model | Not yet tried | Not yet measured | Yes, one answer per criterion |

The F1 values come from the [baseline model report](../reports/baseline-model-report.md), which uses a small test set of 73 papers. The regex score cutoff was picked on that test set, so its value is optimistic.

The main attraction of a decision model is the last column. Our criteria are already a list of questions, and a decision model can answer each one **without any training data**.

### Proposed Pipeline

The model reads the abstract and answers questions. Plain Python code then applies the rules, so every accept or reject can be traced to a specific answer.

```mermaid
flowchart TD
    A["PubMed abstract"] --> B{"Passes keyword<br/>pre-filter?"}
    B -- "no" --> X["Excluded"]
    B -- "yes" --> C["Decision model<br/>one question per criterion"]
    C --> D["Python rules apply<br/>the selection criteria"]
    D --> E["Likely accept"]
    D --> F["Likely reject<br/>with rejection code"]
    D --> G["Uncertain or not stated"]
    E --> H["Human review"]
    G --> H
    F --> I["Spot-check a sample"]
```

### Turning Criteria Into Questions

| Criterion | Rejection code | How to check it |
|---|---|---|
| Keyword pre-filter | None | Code, as `src/filter-unextracted-papers.py` does now |
| Endpoint reported (BRFS, OS, MFS, CSS) | 2 | `noul`: one question per endpoint |
| Risk stratification (D'Amico, Zelefsky, NCCN) | 3 | `noul` |
| EBRT dose of at least 72 Gy | 4 | `choice`: 72 Gy or more, under 72 Gy, not stated, not applicable |
| Number of patients | 5 | `choice`: under 50, 50 to 99, 100 or more, not stated |
| Median follow-up of at least 5 years | 6 | `choice`: 5 years or more, under 5 years, not stated |
| Clinical rather than pathologic staging | 7 | `choice`: clinical, pathologic only, not stated |
| Peer-reviewed journal article | 8 | PubMed publication metadata, not the model |
| Treatment modality | None | `noul`: one question per modality, because a paper can compare several |

Two points matter here:

- **"Not stated" is not a rejection.** Abstracts often omit dose, staging and follow-up. Send these papers to a person, who can read the full text.
- **Check the numbers.** Questions about patient counts and follow-up require the model to compare numbers and convert months to years. Measure these separately, and compare them with the regex results.

### Example

This sketch uses Laya's Python interface. **It has not been run against our data.**

```python
import laya
import pandas as pd

questions = {
    "overall_survival": {
        "type": "noul",
        "instructions": "Does the study report overall survival?",
    },
    "risk_groups": {
        "type": "noul",
        "instructions": "Are patients grouped into low, intermediate or high "
                        "risk using D'Amico, Zelefsky or NCCN criteria?",
    },
    "follow_up": {
        "type": "choice",
        "instructions": "What is the median follow-up?",
        "criteria": {
            "long": "5 years (60 months) or longer",
            "short": "shorter than 5 years",
            "not_stated": "the median follow-up is not reported",
        },
    },
}

# Run from the src/ directory
agent = laya.load("convaiinnovations/laya")
papers = pd.read_csv("../data/labeled-dataset.csv")

for paper in papers.head(10).itertuples():
    state = f"{paper.title}\n\n{paper.abstract}"
    answers = agent.predict(state, questions)["answers"]
    print(paper.pmid,
          answers["overall_survival"]["noul"],
          answers["risk_groups"]["noul"],
          answers["follow_up"]["choice"])
```

Kev uses the same question format. Start its server, then send `state`, `model` and `questions` to `/v1/systemone`:

```sh
git clone https://github.com/jaredpalmer/kev.git && cd kev
uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

### Which Model to Try

| Your hardware | What to try | Caveat |
|---|---|---|
| Apple Silicon Mac with 32 GB | Kev-4B | A good first test |
| Rented server GPU | Kev-4B, then a 27B model if accuracy falls short | Pay by the hour |
| Intel Mac | Laya, or H2O-Lightning-4B through llama.cpp | Kev needs PyTorch 2.6 or later, which has no Intel Mac build |
| No local setup | Hosted Jev, as a reference point | Not open; early access had a waitlist |

Our recommendation is to **start with Kev-4B**. It needs no training and uses the same request format as Jev, so the two are easy to compare.

On an Intel Mac, Laya's author [documents these version pins](https://github.com/NandhaKishorM/laya/blob/main/LOCAL_SETUP.md) (we have not tested them):

```sh
conda create -n laya python=3.11
conda activate laya
pip install "torch==2.2.2" "transformers==4.57.6" "numpy==1.26.4" "huggingface_hub==0.36.2" laya
```

Note that some of our abstracts, plus the question text, will not fit in the English Laya checkpoint's 512 tokens. The median title plus abstract is about 260 words, and the longest is nearly 700.

Our data is published PubMed abstracts, so sending it to a hosted service raises no patient-privacy concern. At Jev's [listed price](https://www.datacamp.com/blog/system-one-models-jev) of $0.042 per million input tokens, screening our 4,211 filtered candidates should cost well under $1.

### What the Research Suggests

The early evidence is encouraging, but it is almost all about hosted Jev, not the open models.

- A [preprint on two bipolar disorder reviews](https://www.medrxiv.org/content/10.64898/2026.09.25.26364021v1.full) screened 4,527 records with Jev. At a 50% cutoff, sensitivity and specificity were 99.6% and 98.9% on one review, and 93.2% and 93.5% on the other.
- A [preprint on ranking records for review](https://www.medrxiv.org/content/10.64898/2026.10.09.26365173v2) found that Jev ranked papers well without training labels. A fixed score cutoff still missed the 95% recall target in 3 of 28 Cochrane reviews.
- A [benchmark of decision models](https://arxiv.org/abs/2610.00346) found that when task labels exist, a fine-tuned DeBERTa classifier had the highest accuracy on all but one benchmark. It included no biomedical screening data.

For us, this means that **decision models complement PubMedBERT rather than replace it**:

1. Use a decision model as a zero-shot baseline and to explain rejections.
2. Use its answers to suggest labels for the unlabeled candidates, after a person has checked a sample.
3. Keep fine-tuned PubMedBERT as the preferred route for the accept/reject classifier.

## Evaluation Plan

1. **Hand-label the criteria.** `labeled-dataset.csv` records only accept or reject. Label about 50 papers criterion by criterion, so we can measure each question.
2. **Write the questions** and refine their wording on a training split only.
3. **Compare on the same test split** as the [baseline report](../reports/baseline-model-report.md), then repeat with 5-fold splits because the test set is small.
4. **Report recall first.** Wrongly dropping an eligible paper costs more than reviewing an extra one.
5. **Choose probability cutoffs on our own data.** Do not assume the shipped probabilities are calibrated.
6. **Check for dataset shortcuts.** Positive papers were collected by risk category and negative papers by publication year. Do not pass `risk_category` or `year_group` to any model.

## Dataset Notes

!!! warning "Known issues, not yet fixed"
    We found these in `data/labeled-dataset.csv` on 3 December 2026 and have **deferred the fixes**. Keep them in mind when reading any accuracy figure.

- **`year_group` is empty for all 120 accepted papers.** Only the 244 rejected papers have it. Use the `year` column to compare publication years. This affects the year check described in [Fine-Tuning PubMedBERT](../workflow/fine-tune-pubmedbert.md).
- **`risk_category` is empty for all rejected papers.** Only accepted papers have it, so a split cannot be stratified by risk category across both labels.
- **Publication year differs sharply by label.** Accepted papers date from 1999 to 2014. Rejected papers date from 2005 to 2022, and 128 of the 244 are from 2015 or later. A trained model could use clues about a paper's era to predict rejection.
- **PMID [15774239](https://pubmed.ncbi.nlm.nih.gov/15774239/) is labeled both accepted and rejected.** The baseline script excludes it. The example code above does not.

## References

- [TypeSafe's Jev explained](https://www.datacamp.com/blog/system-one-models-jev) (DataCamp)
- [Kev repository](https://github.com/jaredpalmer/kev)
- [Laya model card](https://huggingface.co/convaiinnovations/laya)
- [Independent study of Laya's calibration](https://arxiv.org/abs/2609.33843)
- [H2O-Lightning-4B GGUF files](https://huggingface.co/h2oai/h2o-lightning-4b-gguf)
- [Clef-flash model card](https://huggingface.co/Cloudflare/clef-flash)
- [Mammoth-1 model card](https://huggingface.co/baselabs/mammoth-1)
- [Benchmarking decision models against trained classifiers](https://arxiv.org/abs/2610.00346)
- [Title and abstract screening with Jev](https://www.medrxiv.org/content/10.64898/2026.09.25.26364021v1.full)
- [Label-free ranking for systematic review screening](https://www.medrxiv.org/content/10.64898/2026.10.09.26365173v2)
