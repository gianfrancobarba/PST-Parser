# The parser: technical reference

This file documents the `pstparser` package in detail: the corpus it is trained on, the artefacts of
a run, the metrics of its intrinsic evaluation and the choices made when porting the starting
prototype. The overview of the project is in [README.md](README.md); installation and command-line
options are in [INSTALL.md](INSTALL.md).

## Leaves as lists of segments

Every leaf of the taxonomy is a **list of segments**: a category can occur in several places of the
prompt, and keeping its pieces apart is what allows the original text to be rebuilt. How the
discontinuity is marked depends on the format the corpus is annotated in: in a spreadsheet with the
`<sep>` token, because a cell holds a single string; in a text file by writing one segment per list
item, because a sequence needs no token to say where it splits.

## Artefacts of a run

Every `train` run writes a directory under `outputs/`:

| File | Content |
|---|---|
| `adapter/` | LoRA weights and tokenizer |
| `train_manifest.json` | v2 manifest of the stage: configuration, hashes of the recorded inputs and of the code snapshot, seed, versions and available training metadata |
| `training_metrics.jsonl` | Metrics emitted by the trainer, one per line |

New manifests are separate per stage: `prepare_manifest.json`, `train_manifest.json`,
`generate_manifest.json`, `score_manifest.json` and `align_manifest.json`. Preparation saves its
manifest in the directory of the prepared data. `run_manifest.json` is a name found in historical
artefacts, not the one of new runs. Hashes and configuration improve traceability, but they do not
guarantee bit-for-bit reproducibility, nor do they prove on their own that every external artefact
can be recovered. A null digest marks an input that was not available.

`generate`, `score` and `align` in turn write `predictions.jsonl`, `results.json`,
`eval_details.jsonl` and `alignments.jsonl`. Without `--run-dir`, `score` and `align` create a new
`score-...` or `align-...` subdirectory under `training.output_dir` (`outputs/` by default), never
next to the predictions, so that a recomputation never writes into `results/`. Collisions with
artefacts of the same stage are refused: choose a new directory instead of deleting or overwriting
historical runs.

## Intrinsic evaluation

Generation is separate from computing the metrics. `generate` loads the model and stores the
predictions; `score` reads that file without loading any model. Time and memory depend on the data.
The historical predictions in `results/` allow recomputations on a CPU, keeping track of the version
of the metrics.

The content metrics are computed on the predictions that are well formed:

| Metric | Meaning | Expected value |
|---|---|---|
| Validity (JSON validity) | share of predictions that parse **and** follow the schema | high |
| Per-leaf F1 | token agreement with the reference, per leaf, with its support | high |
| Confusion matrix | which node every prompt token was assigned to, against the right one | diagonal |
| Tree edit distance | how many edits separate the predicted structure from the expected one | low |
| Absent-token rate (`hallucination rate`) | share of distinct extracted tokens absent from the prompt | zero |
| Coverage | share of distinct prompt tokens placed in a node | one |
| Normalised legacy reconstruction | reconstruction of the aligned subset with normalisation; does not prove full fidelity | high |
| All leaves accounted for (v2) | share of predictions with no extracted leaf left unplaced | one |
| Strict full reconstruction (v2) | all leaves accounted for and exact textual reconstruction | one |
| Placed phrases | share of generated phrases found in the prompt | one |

None of these numbers says how much the fine-tuning added: that needs a point of comparison.
`generate` without `--adapter` makes the base model answer on the same test set with the same system
prompt, and it is the cheapest comparison available, since it needs no training.

The prespecified admission criterion of H3 in the empirical study (the parser `gate`) uses its own
macro F1: per prediction and leaf, the distinct tokens assigned to the leaf; overlap, predicted and
reference token counts summed over the valid predictions; the F1 of each leaf averaged over the leaves
with reference support (`MACRO_F1_DEFINITION` in `src/pstparser/empirical/auto.py`). Its thresholds
are in `protocol/hauto/gate-thresholds.json`.

### Reconstruction and positions

The model generates only the text of the leaves. A second stage, deterministic and model-free, places
every phrase back in the prompt it was extracted from and derives its position: every phrase claims a
character interval, two intervals cannot overlap, and the position is the rank of the interval. From
there come the artefact with `{"position": ..., "phrase": ...}` leaves and the reconstruction check.
The old field `exact_reconstruction_rate` keeps its legacy meaning: it normalises whitespace and can
ignore unplaced leaves. The new v2 reports add `aligned_subset_reconstruction_normalized_rate`,
`all_leaves_accounted_for_rate` and `strict_full_reconstruction_rate`. Compare metrics of the same
version, and never relabel historical results as strict. None of these measures replaces the
validation of the schema or a human check of the categories.

Coverage is only a substitute for that property: it says which words were placed, never in which
order. An output that shuffled all the phrases would still get full coverage.

The behaviour of each metric is locked by golden cases in `tests/metrics/cases/`, with the expected
scores versioned next to them: an unexplained change is a defect, not a silent change of meaning.

### Constrained decoding

Setting `inference.structured_output: true` (needs the `structured` extra) asks for decoding
constrained by the schema. Backend compatibility, completion within the budget and the absence of
errors must be checked: **it is not an unconditional guarantee of valid JSON**. Measure validity,
truncations and failures anyway, and keep them apart from the quality of the content.

In that mode the observed validity is driven by the external constraint and does not measure by
itself how well the model learnt the format. The value lies in comparing the two runs: free, to
measure how much the model has internalised the format; constrained, to assess the content at equal
format.

## Configuration

Configurations are YAML files composed on two levels:

- `configs/_base/` holds the reusable fragments (corpus, model, training, evaluation);
- `configs/experiments/` holds the experiments, which declare `extends` on the fragments and
  override only what changes.

`configs/experiments/baseline.yaml` is the reference experiment: every other configuration should
be expressed as a delta from it, so that comparisons stay meaningful.
`configs/experiments/hauto-parser.yaml` pins the initial parser used for the parser-generated PST.
The generation configurations of the study are in `protocol/configs/`.

The resolved configuration is serialised with the artefacts of every run, so the exact parameters a
result was produced with can always be traced.

## Corpus partition

Three sets, not two. Watching a set during training and then reporting results on the same set does
not measure generalisation: it measures how well training was stopped. The **validation** set is what
the training loop may look at; the **test** set is what results are quoted from, and it is read once.

Records that share a prompt end up on the same side. The corpus contains repeated prompts, and leaving
one in training and another in test would allow being evaluated on text already seen. Records that
are identical in both prompt and annotation are reduced to one.

`generate` writes predictions for the **test** split by default; `--split val` is for checks made
during development.

## Corpus formats

A source declares how it is written. Inferring it from the suffix would make the behaviour depend on
how the file was named, and would say the same thing twice (in the extension and in the presence of a
sheet) with nothing keeping the two in agreement.

| | `excel` | `yaml` |
|---|---|---|
| What it is | The delivered spreadsheet | Annotations written in this repository |
| `sheet` | required | absent |
| `fixes` | allowed | forbidden: the file itself is corrected |
| Leaf addressed by | column header | path in the taxonomy |
| Disjoint segments | `<sep>` token in the cell | one list item each |

```yaml
data:
  sources:
    - path: data/raw/prompt_dataset_v2.xlsx
      sheet: prompt_dataset_v2
      fixes: data/raw/annotation_fixes.yaml
    - path: data/annotated/reasoning.yaml
      format: yaml
```

A record annotated as text can be read in full in a diff, which is why the format exists: reviewing
a hundred annotations line by line is not the same as opening a binary. And by naming the leaves by
path, a file written here does not inherit the `CONSTRAINS` header that the delivered spreadsheet
carries for compatibility.

```yaml
records:
  - paradigm: tree_of_thoughts
    prompt: |-
      class A: pass

      class B: pass

      Rename these classes to something meaningful.
      Do not change their behaviour.
    leaves:
      main_instruction: Rename these classes to something meaningful.
      context.constraints: Do not change their behaviour.
      context.data:
        - "class A: pass"
        - "class B: pass"
```

An omitted leaf has no segments; a string is one segment; a list is one segment per item. The prompt
must be written as a **literal** scalar (`|-`): the folded one (`>-`) turns line breaks into spaces,
and the text would change without saying so.

## Corrections to the annotation

The spreadsheet in `data/raw/` is an input and stays exactly as it was delivered. The corrections
live in `data/raw/annotation_fixes.yaml`, each with the row it applies to and the reason it was made:
quotes added during copy and paste, one character typed for another, a passage rewritten in the first
person, a cell the spreadsheet read as a formula and destroyed. A correction that no longer describes
its cell is an error, not a no-op, so the corpus and its corrections cannot drift apart unnoticed.

The mechanism applies to spreadsheet sources only, a restriction stated by the schema. It exists
because that file cannot be edited; an annotation written here is corrected where it is, and the
history of what changed is already the diff. Two places to look for the truth of a record are worse
than one.

## Expanding the corpus

The delivered spreadsheet comes from real conversations between developers and an assistant, where
direct requests dominate: the branches of the taxonomy that describe reasoning appeared three times
in 975 records, so three leaves out of nine could be neither learnt nor measured. The `synth` command
generates additional prompts for those paradigms, starting from thirty hand-written seeds in
`data/seeds/paradigms.yaml`.

```bash
uv run pstparser synth --config configs/experiments/baseline.yaml
```

The provider is any service with a chat-completions endpoint compatible with the OpenAI format; the
credential is read from the environment, never from a configuration file.

**The command produces prompts, not annotations.** The output is a file with the prompt and the
paradigm filled in and the nine leaves empty, in the same format `prepare-data` reads: it must be
labelled before it can come back in. That step stays human work.

The format is the same on purpose. Transcribing 150 prompts from one format to another means 150
chances of breaking the exact extraction, and the downstream check would report a transcription
error as if it were an annotation error.

The annotated file is not merged into the starting corpus: it is added to `data.sources`, which
concatenates the sources while keeping them as separate files. The delivered material stays apart
from what was annotated later, and `prepare-data` reports how many records each source brought.

## Corpus audit

```bash
# Read-only diagnostics: uncovered text, tolerant matches, possible families of duplicates
uv run python -m pstparser.data.audit --config configs/experiments/baseline.yaml --output outputs/new-run/corpus-audit.json
```

The audit corrects neither annotations nor partitions: the candidates (Jaccard similarity above
`--similarity-threshold`, 0.9 by default) are to be reviewed by a person. The output file must be new
and its directory must already exist.

## Colab notebooks

`notebooks/colab.ipynb` clones the repository and calls the same command-line interface used locally
and in a container. It holds no logic: duplicated logic would be the first thing to drift from the
rest of the project. `notebooks/downstream.ipynb` and `notebooks/hauto-parser.ipynb` are the
launchers of the code generations and of the initial-parser runs of the study, from a source archive
of a clean committed tree. The launchers of the added exploratory analyses are in
`results/r4/notebooks/` (retrained parser) and `results/s/notebooks/` (parser-generated PST on
security).

## Known limits

- **The delivered spreadsheet is not the one used in the original work.** The starting notebook reads
  a file of about 1,208 rows that was not delivered; this repository holds the 975-row version. The
  numbers are therefore not directly comparable with the published ones. If the original file were
  recovered, it would be enough to add it to `data.sources` in `configs/_base/data/`.
- **The support of the `reasoning` branch is modest and curated.** Its three leaves count 113, 86 and
  33 records out of 1,123, almost all from the prompts annotated here: the delivered spreadsheet had
  three in total. The scores on those nodes must be read with their support, and the prompts that
  exercise them were generated and chosen to exercise them; they are not a sample of how those
  paradigms occur in real conversations.

## Porting notes

Some elements of the starting notebook were not ported:

- a second inference loop, a duplicate of the first but without the chat template and the system
  prompt, and with a generation budget too small to complete the outputs;
- a cell without source;
- a set of validation classes never instantiated, which declared fields inconsistent with the targets
  actually produced. The validation schema is generated from the taxonomy, so it is consistent by
  construction;
- dependencies installed and never used;
- shell commands and interactive authentication, replaced by programmatic equivalents and environment
  variables.

## Package dependencies

Dependencies between packages are acyclic and point downwards: `pst/` depends on nothing, `data/`
depends on `pst/`, `evaluation/` depends on `data/`, and only `models/`, `training/` and `inference/`
touch PyTorch. This direction is what makes an evaluation environment without the model stack
possible.
