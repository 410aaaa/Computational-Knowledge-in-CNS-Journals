# Identifying and organizing computational knowledge

Code for an information processing workflow that identifies computation-related publications, assigns overlapping disciplinary labels, and analyzes thematic structure. The study uses research articles and reviews from *Cell*, *Nature* and *Science* during 2016-2025.

## Workflow

- **Q1:** frozen SPECTER2 classification embeddings, XGBoost screening, nested cross-validation, supplementary keyword candidates, and stratified corpus-audit sampling. Keyword matches do not override model predictions.
- **Q2:** nine anchor similarity scores and seven formal categories; comparison of baseline, proximity and query-proximity encodings; independent disciplinary classifiers and thresholds selected using development-only nested cross-validation. Each publication receives one to three labels, with fallback and overflow cases flagged.
- **Q3:** BERTopic for the full corpus and disciplinary ONLY/INCLUDE subsets; repeated seeds, keyword-quality diagnostics, annual tables, and complete-link topic merging based on centroid cosine similarity.

Within a discipline, **ONLY** means assignment to that category alone. **INCLUDE** means assignment to that category and at least one other. Their sets are disjoint within a category; coverage overlaps across categories. Local topic IDs are specific to each independently fitted model.

## Repository layout

```text
Q1/                  Screening, keyword rules and audit evaluation
Q2/                  Disciplinary classification and descriptive analysis
Q3/                  Topic modeling, quality evaluation and similarity merging
templates/           Input schemas and synthetic examples, not study records
run_project.py       Stage-by-stage entry point
requirements.txt     Versions recorded for the study environment
```

The release contains no study records, reference labels, fitted models, embeddings, predictions or experimental results. Input templates describe the required fields. Access to the underlying records and reference annotations is required to reproduce the study; the templates alone cannot reproduce the reported results.

## Installation

Use Python 3.11 in an isolated environment:

```bash
python -m venv .venv
# Activate .venv using the command for your operating system.
python -m pip install -r requirements.txt
```

The requirements record the source environment rather than a universal compatibility guarantee. CPU execution is supported. Initial model downloads require access to Hugging Face. Q3 expects a local model cache; prepare it before running Q3:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2')"
```

## Inputs

Place privately obtained inputs in these locations:

| Path | Required content |
| --- | --- |
| `Q1/inputs/corpus_2016_2025.xlsx` | Full candidate export with `Article Title`, `Abstract`, `Publication Year`, `Source Title`, `Document Type`; retain DOI and source identifiers when available |
| `Q1/inputs/train_labeled.xlsx` | `Article Title`, `Text`, `is_computer` (0 or 1) |
| `Q1/inputs/keyword_merge_decisions.csv` | One decision per generated candidate: `paper_id`, `title`, `add_to_final` (0 or 1), `decision_origin` |
| `Q2/inputs/development_labels.csv` | `paper_id`, `gold_disciplines` (JSON array of formal category names), plus annotation evidence/provenance |
| `Q2/inputs/test_reference_labels.csv` | Separate reference labels using the same schema |
| `Q2/inputs/split_definition.json` | `development_ids`, `test_ids`, `excluded_prior_ids` |

Q1 creates `paper_id` from the first 24 hexadecimal characters of SHA-256 over the lowercased title with normalized whitespace. Q2 labels and split IDs must match the Q1 final selection. A changed selection can invalidate an existing split; the runner stops instead of silently reinserting records. Actual annotation provenance must be documented; sample schemas are not independent reference labels.

Configure Q1 using `Q1/config.json`, Q2 encoding using `Q2/encoding_config.json`, and Q3 using `Q3/q3_config_template.json`. The seven formal categories and two supplementary anchors are defined in `anchors_v2.json`. Some earlier Q2 modules are retained as imported helpers; the entry point below uses `q2_independent_disciplines.py` for current classification.

The archived dual-threshold report command is intentionally unavailable; use `run_project.py q2-report` for the current workflow. Numerical screening, calibration and clustering rules are retained from the source project; console messages, documentation and report filenames have been translated into English.

## Running

Run from the repository root. Existing frozen outputs are protected from overwriting.

```bash
python run_project.py status
python run_project.py q1-train
python run_project.py q1-predict
# Complete keyword_merge_decisions.csv from the generated candidates first.
python run_project.py q1-merge
```

Corpus-level validation is a separate step. Complete the generated `Q1/results/audit_to_label.xlsx` before evaluating it:

```bash
python run_project.py q1-audit --labels results/audit_to_label.xlsx
```

Prepare and calibrate Q2 using development labels only:

```bash
python run_project.py q2-prepare
python run_project.py q2-score
python run_project.py q2-setup
python run_project.py q2-cv
python run_project.py q2-freeze
```

The study rerun attaches a **previously used reference set after freezing**. This is historical re-evaluation, not a new blinded test:

```bash
python run_project.py q2-replay-test
python run_project.py q2-evaluate
python run_project.py q2-apply
python run_project.py q2-report
python run_project.py q2-analyze
```

Modeling and full-corpus topic merging:

```bash
python run_project.py q3-prepare --seeds 42 43 44
python run_project.py q3-run
python run_project.py q3-quality
python Q3/q3_merge_by_similarity.py --threshold 0.65 --out results_granularity_v2/similarity_merged_t065
```

Repeat the last command with a different threshold and output folder to compare merging granularity. It does not reassign outliers. Disciplinary integrated-theme naming is interpretive post-processing; the code generates naming templates rather than automatically supplying manuscript theme names.

Outputs are generated under `Q1/results`, `Q2/results`, `Q2/work`, and the Q3 result/cache directories specified by its configuration. They are excluded from version control.

## Verification and interpretation

```bash
python -B -m unittest discover -s . -p test_fresh_project.py
python -B -m unittest discover -s Q2 -p "test_*.py"
python -B -m unittest discover -s Q3 -p "test_*.py"
```

Nested cross-validation estimates performance on the labelled collection, not precision or recall in the full corpus. Categories without positive development examples are disabled. Topic counts depend on sample size and clustering settings and do not establish intrinsic thematic diversity.

The source cleaning policy is retained for review: title normalization handles case and whitespace, but does not perform DOI deduplication. The UT branch checks a column named `UT`; exports using `UT (Unique ID)` need explicit handling. Inspect duplicate DOIs before claiming unique-publication counts. This release does not silently change the study's cleaning policy or repair its data.
