# QIRA reproducibility

This repository accompanies the study of how low-bit weight quantization changes the order of answer candidates in visual question answering. The Quantization-Induced Reordering Audit (QIRA) is the study's audit protocol. It aligns scores across precisions, compares observed pair reversals with an equal-energy reference, and forecasts reversals from scores on separate donor images. The replay also reproduces the reference-label lookup and shortlist coverage analyses and regenerates the four manuscript figures.

## Run on CPU

Use Python 3.12 from the repository root. The first replay verifies that the Qwen and Gemma W4 versus W8 estimates match the recorded GPTQ and AWQ results exactly. The full replay also rebuilds the historical QIRA analyses, runs their independent audit, checks the manuscript control experiments, and writes four vector figures to the output directory.

```bash
python -m pip install -r requirements.txt
python reproduce.py --width-only
python reproduce.py --output reproduction-output
```

The full run takes a few minutes and requires a new output directory. It runs from a temporary copy of the historic score packets. The generated JSON includes the analysis status and effective sample counts. `QIRA_INDEPENDENT_AUDIT.json` records the checks on the replayed analysis. `qira_controls_results.json` records the manuscript control estimates, and `figure_data.json` contains the plotted values.

## Evidence and source code

| Path | Contents |
| --- | --- |
| `replay/v7执行_20261121/` | QIRA code, reference outputs, and notes on estimands, prediction and power |
| `replay/v*执行_*/` | Versioned score packets, paper-relevant qualification and gate results, and replay dependencies |
| `replay/manuscript_draft/` | Four figure generators, provenance, and replay of the manuscript control experiments |
| `formal/qwen_same_method/` | Qwen3-VL-8B GPTQ and AWQ W4/W8 scores, route selections, and analysis |
| `formal/gemma_width_vqa/` | Gemma-3-4B-IT GPTQ and AWQ W4/W8 scores, sealing record, and analysis |
| `inference/` | Original scoring, quantization, role construction and model loading code, plus checkpoint identifiers |

The score packets contain experiment-specific sample IDs, selected answer menus and mappings, logits, released reference coordinates, held-out vote summaries, and analysis metadata. The historical archives retain the JSON paths expected by the original analysis scripts. The v6.2 engineering packet includes two TextVQA examples used in Figure 1. The source benchmarks and checkpoint weights are obtained separately from their maintainers. [Data provenance](DATA.md)

The GPU code preserves the experiment’s original file layout. Starting a new scoring run requires staging source assets and model revisions, reconstructing the cohort rosters and preprocessing, and building the historical packed-quantization dependencies where applicable. `formal/*/ENVIRONMENT.txt` records the tested environment for the two width experiments. `inference/model_sources.json` records model repository IDs and revisions. This package was validated through the CPU score replay.

The Qwen and Gemma same-method experiments used separate VQA v2 cohorts. The full Qwen width experiment also includes VizWiz, TextVQA and ChartQA. The historical QIRA records distinguish the earlier independent v6.8 target evaluation from exploratory v7 reanalysis, and the prospective H3 check stopped at its power gate.

The original reproduction code is available under the MIT license. Benchmark-derived material follows the terms of its upstream source. [Code license](LICENSE) · [Data provenance](DATA.md)
