# Graph2Path

Graph2Path is an end-to-end framework for multi-step retrosynthesis. Its core idea is to inject both **global structural information** and **reaction-center reactivity signals** into route planning. This repository includes scripts for training, inference, data preprocessing, and evaluation.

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

Python 3.10 is recommended (3.9/3.11 should also work). Install dependencies in a virtual environment:

```bash
pip install -r requirements.txt
```

> Note: `torch-geometric` and `torch-scatter` installation depends on your CUDA/PyTorch version. If installation fails, follow the official PyG installation guide: [PyTorch Geometric Installation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## Data and Configuration

The main config file is `graph2path/utils/config.yaml`. Important fields:

- `context.templates_path`: template library (pickle)
- `context.building_blocks`: building-block table
- `dataset.routes_path`: route dataset for train/valid/test
- `train.results_path`: output directory for checkpoints and results

Make sure all file paths are updated to valid local paths before running.

## Training

Run from the project root:

```bash
python runner.py -c graph2path/utils/config.yaml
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

- The code imports modules using the `retrosynformer.*` namespace. Ensure your local package/module path matches this expectation (for example, by exposing the correct package root through `PYTHONPATH`).
- Before inference, verify that configuration keys such as `tau`, `mu`, and `debug_prior_score` are defined in your config.
- Dependencies like RDKit and PyG are sensitive to OS/CUDA combinations; it is recommended to validate imports in a minimal script before launching full training.
