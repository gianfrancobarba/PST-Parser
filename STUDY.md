# The empirical study: status and provenance

This file states what the empirical study is, where its protocol is fixed and how the evidence it
rests on was produced. The overview of the project is in [README.md](README.md); the frozen protocol
is described in [protocol/README.md](protocol/README.md).

## Status

**The study is closed.** It asks whether presenting a programming task to an LLM as a PST, with the
same source text, instead of as the original text changes the correctness and the security of the
generated code.

- Prompt forms: the original text (`T`), the reference PST (`H-gold`), the JSON-wrapped text (`E`,
  the text inside `{"prompt": ...}`), the flat per-category JSON (`F`) and the parser-generated PST
  (`H-auto`).
- Generator: Qwen2.5-Coder-7B-Instruct.
- Correctness: BigCodeBench-Instruct, with the official tests of the benchmark.
- Security (exploratory): LLMSecEval, with CodeQL.

## Provenance

- **Prespecified protocol.** Everything the study depends on is in `protocol/`: samples,
  configurations, prompt variants, oracle settings, security cards, analysis designs and the analysis
  plan (`protocol/analysis/plan.md`). The reference annotations are in `data/annotated/`. The protocol
  was frozen once, in commit `394c893` (`protocol/protocol-freeze.json`), and that commit was pushed
  to the public remote before the first final generation; the push is the preregistration. It is not
  a registered report: the protocol was neither reviewed nor accepted before the collection. Final
  commands verify the freeze and run on an extraction of `git -c core.autocrlf=false archive 394c893`.
- **Deviations.** Every later change is a dated row of `protocol/deviations.md`. That includes the
  exploratory analyses added after the main results (`G`: conversion with reassignment of uncovered
  text; `R`: parser retrained on the BigCodeBench domain; `S`: parser-generated PST on security) and
  the clean-up of comments, tests and documentation after the study was closed at commit `26e9362`.
  From that clean-up on, the working tree no longer verifies the freeze; the freeze commit does.
- **Reference annotation.** The reference leaves of the annotation units subject to judgement were
  proposed by an LLM; an AI-assisted step drafted a decision and a reason for every unit, which the
  student checked, corrected in part and reviewed further. The reference annotation (`gold` in file
  and command names) is an operational reference: it is never described as written by hand, nor as an
  independent ground truth. An unassisted re-annotation of 30 + 30 prompts, limited to the categories
  of the units subject to judgement, is the agreement check (`protocol/reannotation/`,
  `results/reannotation/`).
- **Results.** The generation journals, oracle outputs and analysis reports are not versioned (size,
  dataset licences and paths of the machine). `results/` holds the tracked results of the study: the
  retrained parser, the re-annotation agreement, the diff from the rule-based pre-annotation to the
  reference annotation, the near-duplicate groups and the Colab notebooks of the exploratory runs (see
  [results/README.md](results/README.md)).

## Design decisions

The design rests on four decisions agreed with the supervisor:

- the reference PST first, even on a subset of prompts; then the PST produced by the parser;
- BigCodeBench-Instruct for correctness;
- CodeQL for security, with its unreliability declared as a threat to validity;
- a second reviewer, for the annotations and for the security judgements, is optional.

## The parsers

The parser run `parser-2026-11-12-r3` (the initial parser) is the one the parser-generated PST of the
main collection used; its identity is pinned in `protocol/hauto/parser.json` and
`configs/experiments/hauto-parser.yaml`. Two provenance caveats hold:

- **Unsloth.** The optimised backend loads its own prequantised repository instead of the requested
  revision, so the model revision of that run is not verified (`revision_verified: false`). The
  downstream generation uses the `hf` backend, which verifies the revision and refuses final runs
  without verification.
- **CRLF.** The source archive of that run was created from a Windows checkout with
  `core.autocrlf=true`: the hashes of some text files in its manifest are those of the CRLF copies,
  not of the git blobs. The model still received LF text, because the files are read with
  `read_text`. New archives are created with `make source-archive`, which uses
  `git -c core.autocrlf=false archive` and verifies the tree.

The parser retrained on the BigCodeBench domain (`r4`) has its own identity in
`results/r4/parser-r4.json`.

The artefacts at the root of `results/` are historical: they do not attest that the current
configurations were trained and evaluated. Recomputations go into new directories and never replace
that evidence.
