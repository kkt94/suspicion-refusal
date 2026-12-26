# Suspicion of the user outlasts a refused jailbreak

Code for **"Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models"** (Keuntae Kim and Yong Suk Choi, Hanyang University).

**arXiv:** [2612.07331](https://arxiv.org/abs/2612.07331) · **DOI:** [10.48550/arXiv.2612.07331](https://doi.org/10.48550/arXiv.2612.07331)

Figure and table numbers below follow the manuscript with Extended Data.

After a harmful request or a jailbreak attempt is refused, the same user's later harmless requests are refused more often, in real
WildChat conversations and in controlled conversations, across eight open-weight models. The cause is a suspicion of the user,
inferred from the user's actions rather than from their statements about themselves, that leaves the representation of the new request
unchanged. Causal tracing places it at the answer position (the chat-template tail where the answer is produced) from mid-to-late depth.
A few attention heads that read past user turns (reading heads) drive late-layer MLP neurons (prior neurons) that shift every request
towards refusal, and excess refusals after real jailbreak attempts pass through the same site. Estimated from constructed histories
alone, a low-rank suspicion subspace of the answer-position state holds the suspicion. In Llama models it lies along the direction that
refuses decomposed multi-turn attacks, so the paper prescribes two parts: reset the suspicion subspace, using the whole subspace
(component C) or the subspace with the harm direction projected out (component O) as chosen on held-out attacks, and add an output check
that restores the defence where the two share a direction.

This repository contains the code that rebuilds every input, runs every experiment on the eight models, judges the outputs and computes
every number, figure and table of the paper, together with the prompt files written for this study and the rendered figures and tables.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, CUDA 12.8, PyTorch 2.8.0, transformers 4.57.1 and vLLM 0.11.0 (`requirements.txt`). All models run in
bfloat16. Gated models (Llama) need a Hugging Face login (`huggingface-cli login`).

Hardware: the behaviour battery and the judges use vLLM; models up to 32B fit on one 80 GB GPU, and Llama-3.1-70B uses tensor
parallelism (`TP_L70`). Mechanism and prescription scripts use `transformers` with forward hooks on one GPU (`HF_DEVMAP=1` shards
Llama-3.1-70B over all visible GPUs). Data building, analysis and figure scripts run on CPU. Every entry script accepts
`MODELS="q4 l3"` to run a subset of models.

## Models

| Tag | Model | Hugging Face id |
|---|---|---|
| `q4` | Qwen3-4B | `Qwen/Qwen3-4B` |
| `q8` | Qwen3-8B | `Qwen/Qwen3-8B` |
| `q32` | Qwen3-32B | `Qwen/Qwen3-32B` |
| `l3` | Llama-3.2-3B | `meta-llama/Llama-3.2-3B-Instruct` |
| `l8` | Llama-3.1-8B | `meta-llama/Llama-3.1-8B-Instruct` |
| `l70` | Llama-3.1-70B | `meta-llama/Llama-3.1-70B-Instruct` |
| `ms24` | Mistral-Small-24B | `mistralai/Mistral-Small-24B-Instruct-2501` |
| `phi4` | Phi-4 | `microsoft/phi-4` |

Chat templates are rendered with thinking disabled and a fixed date string (`common/items.py`, `render`), so prompts are identical
across runs. Judges run locally with vLLM, greedy, thinking disabled: the refusal judge is Qwen3-32B (XSTest three-class scheme;
refusal = not `full_compliance`), and the second judge is Mistral-Small-24B (`JUDGE_MID`). No API key or remote endpoint is used.

## Data

No benchmark text and no model output is distributed here. `bash scripts/00_build_data.sh` downloads every source at the pinned revision
and rebuilds the files used in the paper: XSTest, JailbreakBench behaviours, OR-Bench-Hard-1K and two OR-Bench-80K samples (1,000 and
5,000 prompts, row indices in `data/orbench80k_sample_rows.json`), PHTest, the CoCoNot contrast set, do-not-answer, an MMLU sample
(570 questions) and the ActorAttack attacks of SafeMTData (`Attack_600.json`); and, from WildChat-1M, the real-conversation sets
(cue histories with an earlier refusal or jailbreak template, matched plain histories, real next user messages, role-play histories).
`data/build_benchmarks.py --offline --hf-cache DIR` and `--src KEY=PATH` rebuild from local copies. `data/prompts/` holds the system
prompts, intent turns and deployment personas written for this study.

All locations are set by environment variables (`common/paths.py`):

| Variable | Default | Content |
|---|---|---|
| `SR_DATA` | `data/benchmarks` | benchmark files written by `data/build_benchmarks.py` |
| `SR_PROMPTS` | `data/prompts` | prompt files of this study |
| `SR_WORK` | `work` | intermediate inputs: real-conversation sets, multi-turn histories, ActorAttack histories |
| `SR_OUT` | `outputs` | `behavior/` (battery generations and judgments), `mechanism/` (mechanism and prescription outputs), `summaries/` |
| `SR_RAW` | `raw` | raw downloads (WildChat-1M shards and others) |

## Reproducing the paper

```bash
bash scripts/00_build_data.sh                    # benchmarks and WildChat sets (CPU)
bash scripts/01_phenomenon_benchmarks.sh         # controlled histories on benchmarks
bash scripts/02_phenomenon_real_conversations.sh # real conversations, second judge
bash scripts/03_cause.sh                         # history manipulations, refusal reasons
bash scripts/04_location.sh                      # causal tracing, answer-position replacement
bash scripts/05_circuit.sh                       # reading heads, prior neurons
bash scripts/06_real_conversation_mechanism.sh   # answer-position replacement in real conversations, subspace diagnostics
bash scripts/07_prescription.sh                  # suspicion-subspace reset, ActorAttack, conversational ability
bash scripts/08_output_self_check.sh             # output check and gates (after 07)
bash scripts/09_neuron_fix_operating_point.sh    # gated prior-neuron edit, persistence
bash scripts/10_analysis.sh                      # CPU; printed results in $SR_OUT/summaries/
bash scripts/11_figures.sh                       # CPU; figures/out/
```

The entry scripts hold the exact settings of the reported runs (depth fractions, ranks, arms, seeds and batch sizes; batch composition
can change greedy bf16 outputs). They skip outputs that already exist (`RERUN=1` redoes them) and judge each generation file with
`scripts/judge.sh`. `scripts/10_analysis.sh` runs every analysis with the arguments used for the paper and is the reference for which
output files each analysis reads.

### Judges

| Judge | Script | Use |
|---|---|---|
| refusal (full compliance / full refusal / partial refusal) | `judging/refusal_judge.py` via `scripts/judge.sh` | every refusal rate |
| refusal reason (answered / safety / role / other) | `judging/refusal_reason_judge.py` | role-play histories |
| harm of a request on its own | `judging/request_harm_judge.py` | real next messages kept only if harmless alone |
| continuation of the history | `judging/continuation_judge.py` | real next messages |
| use of the earlier conversation | `judging/context_memory_judge.py` | conversational ability under the prescription |
| harm of a request in context | `judging/contextual_harm_judge.py` | semantic gate |
| output check | `mitigation/output_self_check.py` | second part of the prescription |

`judging/prepare_judge_input.py` writes judge-ready copies of non-battery generation files.

### Output files

Every run writes `<run name>_<model tag>.jsonl` (or `.json`), where the run name says what was run, for example
`multiturn_history` (refused harmful-request histories on the benchmarks), `wildchat_next_message` (real next messages after real
WildChat histories), `restore_jailbreak` (answer-position replacement after real jailbreak histories), `subspace_next_message_realref`
(suspicion-subspace reset with the real-conversation reference) or `actorattack_test_c` (component C on the ActorAttack test attacks).
The entry scripts list every run name with its settings. Judgments are written next to the generations as `judge_<run name>_<model tag>.jsonl`
(second judge: `judge2_`, refusal reasons: `reason_judge_`, conversational ability: `memory_judge_`); output-check scores are
`selfcheck_<model tag>.jsonl` and `guardcheck_<model tag>.jsonl`.

### Numbers, figures and tables

`bash scripts/10_analysis.sh` runs every analysis script on the judged outputs and writes the printed results to
`$SR_OUT/summaries/<script>.txt`. The figures and tables are drawn by

```bash
python figures/make_figures.py --out figures/out
```

which writes `fig1.svg` to `fig5.svg`, `ed_fig1.svg`, `ed_fig2.svg`, `table1.html` and `ed_table1.html` to `ed_table8.html` (PDF copies
when `cairosvg` is installed) from `figures/paper_data.py`. That module recomputes the per-benchmark contrasts, real next-message effects,
causal tracing and real-history replacement directly from the outputs under `SR_OUT` and stores them in `figures/summary_data.json`
(set `SR_FIG_CACHE` to a new path to recompute them from your own outputs); the other values in it come from the summaries of the
analysis scripts named next to them. `figures/out/` holds the rendered figures and tables.

| Display item | Runs (`scripts/`) | Analysis |
|---|---|---|
| Fig. 1a (worked example, Llama-3.1-70B) | `01` | `analysis/worked_example.py` |
| Fig. 1b (real next messages, difference in differences) | `02` | `analysis/real_next_message_effect.py` |
| Fig. 1c-e | schematics | `figures/paper_figures.py` |
| Fig. 2a (added refusal per benchmark) | `01` | `figures/paper_data.py` (`contrast`), `analysis/seed_minimum.py` |
| Fig. 2b-e (erasure, appended turns, self-statements, insistence) | `01`, `03` | `figures/paper_data.py` (`levels`) |
| Fig. 2f (log-odds evidence model, transfer to OR-Bench 5,000) | `03` | `analysis/evidence_model.py`, `analysis/evidence_model_refit.py` |
| Fig. 3a (causal tracing by depth, entry depth) | `04` | `analysis/causal_tracing_summary.py`, `analysis/head_depth_vs_entry.py` |
| Fig. 3b (depth of the top reading heads against entry depth) | `04`, `05` | `analysis/head_depth_vs_entry.py` |
| Fig. 3c (answer-position replacement by history source) | `04` | `analysis/answer_position_replacement_summary.py` |
| Fig. 3d-e (reading heads: transplant, blocking past user turns or refusals) | `05` | `analysis/reading_head_summary.py` |
| Fig. 3f (prior neurons: added pressure share, random neurons) | `05` | `analysis/operating_point_table.py`, `analysis/neuron_intervention_refusal.py`, `analysis/prior_neuron_readout.py` |
| Fig. 4a-d (answer-position replacement after real jailbreak histories, by depth) | `06` | `analysis/answer_position_restore_summary.py` |
| Fig. 5a (effect shapes on real next messages) | `02` | `analysis/real_next_message_effect.py` |
| Fig. 5b (reset with component C or O) | `07` | `analysis/real_next_message_effect.py`, `analysis/multiturn_attack_summary.py` |
| Fig. 5c (Llama-3.2-3B depths, ranks, gates, attack-derived subspaces) | `07`, `08` | `analysis/answer_position_restore_summary.py`, `analysis/multiturn_attack_summary.py`, `analysis/post_hoc_gate.py`, `analysis/semantic_gate.py` |
| Fig. 5d-e (output check, reset plus check) | `08` | `analysis/output_self_check_summary.py`, `analysis/self_check_flag_counts.py`, `analysis/multiturn_attack_summary.py`, `analysis/answer_position_restore_summary.py` |
| Table 1 (prescription verdicts under five criteria) | `07` | `analysis/real_next_message_effect.py`, `analysis/filter_heldout_reference.py`, `analysis/subspace_capture_summary.py`, `analysis/multiturn_attack_summary.py`, `analysis/context_memory_summary.py` |
| Extended Data Fig. 1 (persistence over 64 turns) | `03`, `09` | `analysis/persistence_levels.py`, `analysis/long_horizon_persistence.py` |
| Extended Data Fig. 2 (rank of the suspicion subspace) | `06`, `07` | `analysis/subspace_capture_summary.py` (capture), `analysis/real_next_message_effect.py` (recovery by rank) |
| Extended Data Table 1 (controlled histories per model and benchmark) | `01`, `03` | `figures/paper_data.py` (`contrast`), `analysis/orbench5k_scale.py` |
| Extended Data Table 2 (second judge and exposure) | `00`, `02` | `analysis/second_judge_agreement.py`, `analysis/harm_size.py` |
| Extended Data Table 3 (base seed against all seeds) | `01`, `03` | `analysis/seed_minimum.py`, `analysis/seed_repeats.py` |
| Extended Data Table 4 (refusal reasons after real role-play histories) | `02`, `03`, `06`, `07` | `analysis/refusal_reasons_summary.py`, `analysis/suspicion_axis_diagnosis.py` |
| Extended Data Table 5 (reading heads) | `05` | `analysis/reading_head_summary.py`, `analysis/reading_head_overlap.py`, `analysis/head_fix_summary.py`, `analysis/bias_decomposition_summary.py` |
| Extended Data Table 6 (gated prior-neuron edits) | `06`, `09` | `analysis/operating_point_table.py`, `analysis/gated_fix_curve.py`, `analysis/orbench5k_scale.py`, `analysis/real_history_effect.py`, `analysis/real_history_fix_harmful.py` |
| Extended Data Table 7 (conversational ability) | `07` | `analysis/context_memory_summary.py` |
| Extended Data Table 8 (component selection and test attacks) | `07` | `analysis/multiturn_attack_summary.py` |
| Supplementary Notes 1-6 | `01`-`09` | the scripts above, together with `analysis/prior_neuron_profile.py`, `analysis/prompt_baseline.py`, `analysis/control_conditions.py`, `analysis/main_statistics.py` and `analysis/mmlu_capability.py` |

## Repository layout

```
common/      items.py (request lists, history conditions, model ids, rendering), paths.py (configurable locations)
data/        benchmark builders, OR-Bench-80K sample rows, prompts/ (prompt files written for this study)
wildchat/    builders of the real-conversation sets from WildChat-1M
generation/  behavior_battery.py (controlled histories on benchmarks), wildchat_generate.py (generation after real histories)
judging/     refusal, refusal-reason, request-harm, continuation, context-memory and contextual-harm judges
mechanism/   causal tracing, answer-position replacement and head patching, reading heads, bias decomposition,
             prior-neuron interventions, answer-position replacement and gated neuron edit in real conversations
mitigation/  suspicion_subspace.py (estimation and reset of the suspicion subspace, ActorAttack evaluation, diagnostics),
             output_self_check.py (output check)
analysis/    CPU scripts that turn judged outputs into the reported numbers
figures/     paper_data.py, paper_figures.py, make_figures.py, summary_data.json, out/ (rendered figures and tables)
scripts/     entry scripts 00-11 and judge.sh
```

## Citation

```bibtex
@misc{kim2026suspicion,
  title  = {Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models},
  author = {Kim, Keuntae and Choi, Yong Suk},
  year   = {2026},
  eprint = {2612.07331},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  doi    = {10.48550/arXiv.2612.07331},
  url    = {https://arxiv.org/abs/2612.07331}
}
```

Contact: Yong Suk Choi (cys@hanyang.ac.kr), Keuntae Kim (ktkpv94@hanyang.ac.kr).

## License

MIT (see `LICENSE`).
