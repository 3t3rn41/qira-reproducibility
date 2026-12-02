# Data provenance

The CPU replay consumes experiment-generated scores and selected annotations in the repository. Dataset images, complete question and annotation sets, tokenizers, model weight files, and runtime packages are acquired separately for GPU scoring. Original sample IDs and cohort roles in the archived records support source matching and pair alignment.

## Main evaluation benchmarks

| Benchmark | Upstream source |
| --- | --- |
| VQA v2 | [VQA downloads](https://visualqa.org/download) |
| VizWiz-VQA | [VizWiz data and task](https://vizwiz.org/tasks-and-datasets/vqa/) |
| TextVQA | [TextVQA data card](https://huggingface.co/datasets/facebook/textvqa) |
| ChartQA | [ChartQA author repository](https://github.com/vis-nlp/ChartQA) |
| AI2D | [Allen Institute diagram dataset](https://registry.opendata.aws/allenai-diagrams/) |

Other historical task names and revisions appear in the versioned score packets. The source maintainers provide the applicable benchmark terms. Reproduction with the archived scores runs locally after the Python dependencies are installed.

## Checkpoints

`inference/model_sources.json` records the original checkpoint revisions for the main model families. The corresponding model cards provide the checkpoint files and terms. [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) · [Gemma-3-4B-IT](https://huggingface.co/google/gemma-3-4b-it) · [Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) · [InternVL2.5-8B](https://huggingface.co/OpenGVLab/InternVL2_5-8B)
