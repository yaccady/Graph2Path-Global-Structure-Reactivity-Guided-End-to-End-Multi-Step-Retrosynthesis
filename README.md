# Graph2Path

Graph2Path is a template-based framework for multi-step retrosynthesis. It combines graph-encoded route states with hierarchical atom- and bond-activity supervision and uses the predicted activities to adjust template logits during branch-aware beam search. This repository includes scripts for training, inference, data preprocessing, and evaluation.

The atom and bond heads are linear regressors trained with mean-squared error against integer hierarchy levels. Their outputs are activity scores, not probabilities; no sigmoid is applied in the paper-aligned model.

## Project Structure

- `graph2path/`: core model, training, and inference logic
- `graph2path/models/`: GNN encoders and graph attention modules
- `graph2path/utils/`: features, reward functions, evaluation, and config helpers
- `graph2path/can/` and `can/`: canonicalization-related scripts
- `reward/`: accessibility predictor and reward dataset preparation
- `data/`: data processing scripts and resources
- `runner.py`: training entrypoint
- `predict.py`: prediction entrypoint

## Environment Setup

Python 3.10 is recommended (3.9/3.11 should also work). Install PyTorch, PyTorch Geometric, and `torch-scatter` first using versions matched to the local CUDA runtime, then install the remaining dependencies in a virtual environment:

```bash
pip install -r requirements.txt
```

> Note: PyTorch, `torch-geometric`, and `torch-scatter` are intentionally not pinned in `requirements.txt` because their compatible wheels depend on the CUDA/PyTorch combination. Follow the official PyTorch and PyG installation instructions for the target machine.

## Paper-aligned configuration

`results/config.yaml` is the configuration reported in the Chemical Papers manuscript. The paper-defining settings are:

| Component | Setting |
|---|---|
| Graph encoder | 3 Chemical GAT layers, hidden size 256, 4 heads |
| Decision Transformer | 6 layers, hidden size 256, 8 heads, sequence length 10 |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Training | batch size 64; policy, atom, and bond loss weights all 1 |
| Inference | beam width 50, activity-guidance weight `mu=0.5` |
| Hardware used for the reported runs | one NVIDIA RTX 4090 GPU |

The electronegativity and bond-energy channels are disabled in this profile because the available preprocessing path supplies constant defaults rather than molecule-specific values. Template-vocabulary size and data paths remain dataset-specific and must match the selected Small, Standard, or Large PaRoutes configuration.

To detect accidental configuration drift before releasing results, run:

```bash
python verify_paper_config.py results/config.yaml
```

## Data and configuration

The manuscript profile is stored in `results/config.yaml`; `graph2path/utils/config.yaml` carries the same model, optimizer, loss, and inference settings with an alternative data-path example. Important fields are:

- `context.templates_path`: template library (pickle)
- `context.building_blocks`: building-block table
- `dataset.routes_path`: route dataset for train/valid/test
- `train.results_path`: output directory for checkpoints and results

Make sure all file paths are updated to valid local paths before running.

## Training

Run from the project root with the manuscript configuration:

```bash
python runner.py -c results/config.yaml
```

After training, model checkpoints and outputs are saved under `train.results_path`.

## Prediction

```bash
python predict.py -d <model_dir> -w 5 -s trajectory_prob
```

Common arguments:

- `-d, --model_dir`: training output directory (contains `config.yaml` and model weights)
- `-w, --beam_width`: beam search width
- `-s, --sort_on`: ranking metric for candidate routes (e.g., `trajectory_prob`)
- `--n1` / `--n5`: evaluate only specific target subsets

Prediction outputs are written to `<model_dir>/bw{beam_width}_sorton_{sort_on}_n1{...}_n5{...}/`.

## Notes

- The repository uses the `graph2path.*` package namespace. Run entry points from the repository root so Python can resolve the local package.
- `results/config.yaml` defines the required `tau`, `mu`, and `debug_prior_score` keys and disables the constant continuous chemistry channels.
- The repository does not redistribute every PaRoutes-derived dataset, template library, stock file, or trained checkpoint. Update the configured paths to the corresponding local artifacts before training or inference.
- Dependencies like RDKit and PyG are sensitive to OS/CUDA combinations; it is recommended to validate imports in a minimal script before launching full training.
