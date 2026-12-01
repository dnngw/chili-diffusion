# Chili Diffusion

Notebook experiments on Stable Diffusion 1.5 with per-class LoRA adapters for
chili leaf disease classification. The workflow audits the original images,
generates and filters synthetic training images, trains ViT-Small and Swin-Tiny,
and analyzes saved predictions.

## Repository layout

```text
chili-diffusion/
├── 01_audit_split.ipynb
├── 02_lora_train_generate.ipynb
├── 03_quality_filter.ipynb
├── 04_classifier_experiments.ipynb
├── 05_analysis.ipynb
├── chili_config.py                  # Storage and cache configuration
├── chili_lib.py                     # Shared training and evaluation utilities
├── requirements.txt
├── scripts/
│   └── clean_notebooks.py           # Clear/check notebook outputs before commit
└── data/
    └── .gitkeep
```

## Dataset

Use version 3 of the
[Chili Leaf Disease Dataset on Mendeley Data](https://data.mendeley.com/datasets/wzc6r6w5w5/3)
by Jahanur Biswas, Md. Shakib Hossain, and Md Mahamudul Hasan.
Dataset DOI: [10.17632/wzc6r6w5w5.3](https://doi.org/10.17632/wzc6r6w5w5.3).
The dataset page lists CC BY 4.0 in its license field. Cite and attribute the
dataset when using it; the dataset license is separate from the source code.

Download the archive using **Download All** and place it at
`<CHILI_ROOT>/data/raw.zip`. Alternatively, extract the images into
`<CHILI_ROOT>/data/raw/` with class folders preserved:

```text
data/raw/
├── Anthracnose/
├── Cercospora Leaf Spot/
├── Leaf Curl Disease/
└── Fresh Leaf/
```

Additional enclosing folders are supported: notebook 01 scans recursively and
identifies classes from parent folder names. It also extracts class ZIP files
inside the main archive. The audit reports the actual image counts after
excluding unreadable images, duplicates, and conflicting labels.

| Original folder / split label | Classifier label | Class index |
|---|---|---|
| Anthracnose | `anthracnose` | 0 |
| Cercospora Leaf Spot | `cercospora` | 1 |
| Leaf Curl Disease | `leaf_curl` | 2 |
| Fresh Leaf | `healthy` | 3 |

Keep the original folder names in the processed dataset. Downstream notebooks
normalize labels after constructing image paths, so existing split files remain
usable without moving or renaming images.

## Storage configuration

Source code stays in the cloned repository. Data and outputs can live either in
that directory or in a separate experiment directory.

| Setting | Default | Purpose |
|---|---|---|
| Repository root | Directory containing `chili_config.py` | Code and dependency files |
| `CHILI_ROOT` | Repository root | Dataset, split, LoRA weights, synthetic images, results |
| `CHILI_CACHE` | `.cache/<experiment-id>/` locally; `/content/chili_cache/<experiment-id>/` in Colab | Rebuildable resized image cache |

Set environment variables **before** running a notebook's configuration cell.
Relative values are resolved against the repository directory. There is no
hardcoded personal Google Drive path. All notebooks in an experiment must use
the same `CHILI_ROOT`. The cache defaults to a separate namespace for each root.

The experiment directory will contain:

```text
<CHILI_ROOT>/
├── data/
│   ├── raw.zip                       # Input archive, if using ZIP input
│   ├── raw/                          # Extracted original images
│   ├── proc512/<original-class>/      # Processed 512 × 512 images
│   ├── audit_report.csv
│   ├── split_seed42.csv
│   └── external/<class>/             # Optional external evaluation images
├── lora/<tag>/<original-class>/
│   ├── pytorch_lora_weights.safetensors
│   └── train_config.json
├── synth/
│   ├── sd_lora/<tag>/<original-class>/
│   │   ├── *.jpg
│   │   └── generation_config.json
│   └── manifest_diffusion.csv
├── preview_sd_lora_<tag>.jpg
└── results_diffusion/
    ├── runs.csv
    ├── preds/*.npz
    ├── ckpt/*.pt
    ├── quality_*.csv
    └── figures/
```

## Run in Google Colab

1. Publish or clone this repository under your GitHub account.
2. Open a notebook from the repository in Colab. Opening a notebook alone does
   not copy `chili_lib.py` or the other repository files into the runtime.
3. Add the following setup cell **above the notebook's existing cells**. Replace
   `YOUR_USERNAME` and the repository name with your actual GitHub location.
   Run this setup in each new notebook runtime.

```python
from pathlib import Path
import os
import subprocess
import sys

repository_url = "https://github.com/YOUR_USERNAME/chili-diffusion.git"
repository_dir = Path("/content/chili-diffusion")
if not (repository_dir / ".git").exists():
    subprocess.run(["git", "clone", repository_url, str(repository_dir)], check=True)

os.chdir(repository_dir)
sys.path.insert(0, str(repository_dir))

# Use any experiment directory you choose in your own Google Drive.
os.environ["CHILI_ROOT"] = "/content/drive/MyDrive/chili-experiments/run-01"
# Leave CHILI_CACHE unset to keep the cache on the runtime's local disk.
```

4. Run the notebook configuration cell. It mounts Drive when `CHILI_ROOT` is
   inside `/content/drive/`, and creates the needed directories.
5. Put the dataset at
   `/content/drive/MyDrive/chili-experiments/run-01/data/raw.zip`, or use the
   extracted folder layout above.
6. Run the dependency cell and then the remaining cells in order. Use a CUDA
   GPU runtime for notebook 02; GPU execution is also recommended for 03–04.
   Analysis notebook 05 can use a CPU.

For an ephemeral run without Drive, omit the `CHILI_ROOT` assignment. Data and
outputs will then be written to `/content/chili-diffusion/` and can disappear
when the runtime is reset. Drive is optional, but persistent storage is needed
to resume experiments across sessions.

To reuse existing Drive experiments, set `CHILI_ROOT` to their current parent
directory containing `data/`, `lora/`, `synth/`, and `results_diffusion/`. Keep
source code in the clone. Start at the first unfinished stage rather than
rerunning the split notebook.

## Run locally

Use Python 3.10 or newer. Notebook 02 requires an NVIDIA CUDA GPU; its training
and generation code does not support CPU-only or Apple MPS execution. The
remaining stages have CPU paths, although training will be slow.

```bash
git clone https://github.com/YOUR_USERNAME/chili-diffusion.git
cd chili-diffusion
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name chili-diffusion --display-name "Chili Diffusion"
python -m jupyter lab
```

Select the **Chili Diffusion** kernel. Install a matching CUDA-enabled PyTorch
and torchvision build for your machine before running GPU stages; Colab
normally provides these. The dependency file does not lock the environment of
the earlier experiments, because that environment was not supplied with the
source code. Capture the working environment for each new experiment:

```bash
python -m pip freeze > environment-local.txt
```

For separate local storage, set this before starting Jupyter:

```bash
export CHILI_ROOT="/absolute/path/to/chili-experiments/run-01"
```

Pretrained models and model weights are downloaded on first use, so initial
execution needs internet access. Model access is subject to the provider's
availability and access requirements. If authentication is needed, use the
runtime's credential mechanism rather than putting tokens in source files.

## Execution order

| Notebook | Prerequisites | Main output |
|---|---|---|
| 01 — audit/split | Raw dataset | Fixed split, processed images, audit CSV |
| 02 — LoRA/generation | Notebook 01 | Per-class adapters and synthetic images |
| 03 — quality/filter | Generated images for each selected tag | Quality reports and frozen image manifest |
| 04 — classifiers | Split, processed images, sufficient filtered images | Run metrics, class probabilities, selected weights |
| 05 — main analysis | Notebook 04 results | English S0–S3 tables, plots, paired comparisons |

Run notebook 01 once. It refuses to overwrite an existing fixed split. To start
a different split or preprocessing experiment, choose a new `CHILI_ROOT`.

In notebook 02, the default `TAGS_TO_RUN = ["full"]` prepares the full-data
regime. Repeat with `["sub50"]`, then `["sub25"]`, before running all 72
classifier experiments. You can filter each completed regime with notebook 03
as you go. The `sub10` split is available but is outside the main experiment.

Notebook 04 checks that every planned diffusion scenario has enough retained
images. If filtering leaves too few, increase `PLAN[tag]["n_gen"]` in notebook
02, generate the additional images, and rebuild the manifest using
`REDO_FILTER = True` in notebook 03 **before** beginning classifier experiments.
Keep generation settings, class folders, and existing images consistent.

Completed adapters, generated images, and completed classifier runs are skipped
when rerunning a stage. An interrupted training run starts again from its
beginning. Do not change hyperparameters while reusing completed artifacts:
run identifiers do not encode every training setting. Use a new experiment
directory when changing the protocol. Do not run concurrent writers against
the same results CSV.

## Experiment design

The main classifier experiment contains **72 runs**: two architectures × four
scenarios × three data regimes × three seeds. Models are ViT-Small
(`vit_small_patch16_224.augreg_in1k`) and Swin-Tiny
(`swin_tiny_patch4_window7_224.ms_in1k`). Classifier seeds are 0, 1, and 2.

| Public label in notebook 05 | Stored ID / legacy label | Training strategy |
|---|---|---|
| S0 | `S0_none` / S0 | Original images, no conventional augmentation |
| S1 | `S1_classic` / S1 | Original images with conventional augmentation |
| S2 | `S3_sd` / S3 | Original and diffusion-generated images |
| S3 | `S4_sd_classic` / S4 | Original and diffusion-generated images with conventional augmentation |

Full-data diffusion scenarios add synthetic images at a 1:1 ratio. For `sub50`
and `sub25`, synthetic images top up each class to its full original training
count. Their adapters and filtering classifiers use only the corresponding
original training subset. Validation and test images remain original-only.

The classifier budget is 600 steps, batch size 16, and learning rate `1e-4`.
Select the best checkpoint using validation macro-F1. Fix the protocol before
viewing test scores. Quality filtering uses confidence 0.70 and a maximum DINO
cosine similarity of 0.95; treat these as experimental settings, not universal
quality thresholds. Optional ratio experiments are disabled by default.

## Evaluation outputs

The analysis includes accuracy, macro precision/recall/F1, per-class metrics,
row-normalized confusion matrices, paired bootstrap confidence intervals, and
per-seed McNemar comparisons. It also supports an optional synthetic-ratio study
and external evaluation when those results exist.

Main outputs are saved in `results_diffusion/`:

- `analysis_metrics.csv`: recomputed metrics with public and stored scenario IDs.
- `table_all_scenarios.csv` and `table_main.csv`: cross-seed summaries.
- `per_class_test_metrics.csv` and `table_per_class_metrics.csv`: class metrics.
- `table_significance.csv`: exploratory paired comparisons.
- `quality_fid_kid.csv`, `quality_memorization.csv`, and `quality_keep_rate.csv`.
- `figures/`: full-data, reduced-data, and confusion-matrix figures.

Notebook 05 (`05_analysis.ipynb`) is the final analysis notebook. It reads
saved training results without retraining the classifiers.

Three seeds share the same test set; they are not independent test datasets.
Bootstrap intervals are conditional on the sampled test images and available
seeds. McNemar p-values are not adjusted for multiple comparisons. Missing runs
are reported; partial summaries should not be presented as complete results.

## Prepare for GitHub

The `.gitignore` excludes datasets, generated images, weights, results, local
caches, and environment files. Keep large artifacts in separate storage. If you
publish selected audit/split CSV files, review their source paths before adding
them deliberately. Clearing notebook outputs does not delete external results.

Clear outputs, execution counts, and runtime metadata before committing:

```bash
python3 scripts/clean_notebooks.py
python3 scripts/clean_notebooks.py --check
```

For a new local repository, create an empty repository on GitHub, then run:

```bash
git init -b main
git add .
git status --short
git commit -m "Prepare reproducible chili diffusion experiments"
git remote add origin https://github.com/YOUR_USERNAME/chili-diffusion.git
git push -u origin main
```

Replace the example GitHub URL with your own. These instructions do not publish
anything until you run them. No source-code license has been selected in this
cleanup; add the license you want to use before distributing the code.

## Troubleshooting

- **`ModuleNotFoundError: chili_config` or `chili_lib`:** run the clone/setup cell
  in the current Colab runtime, or launch Jupyter from the repository root.
- **Missing split, image, or manifest:** verify `CHILI_ROOT` and the execution
  order. Code location and experiment storage are separate.
- **Insufficient synthetic images:** generate more and refilter before freezing
  the classifier experiment; do not silently lower the planned image counts.
- **Changed preprocessing or stale images:** use a new experiment directory and
  rebuild the local cache. Cached files are reused when present.
- **Two active synthetic class folders:** retain one naming convention per
  class and regime; the notebooks reject ambiguous duplicate folders.
- **Dependency import failure:** restart the kernel after installation and use
  a clean compatible environment. Record its package versions with the run.
- **CUDA out of memory:** notebook 02 exposes LoRA and generation batch sizes.
  Finalize any classifier budget changes before running all compared scenarios.

