# IFB-CL: IEEE TIM Code Release

This directory is the minimal code release for the manuscript
"Receiver-Robust RF Fingerprinting Under Measurement Domain Shift via
Invariant Feature Bottleneck and Contrastive Learning."

The release contains only the training, evaluation, preprocessing, and table
aggregation scripts needed for the experiments retained in the final TIM
manuscript. Raw recordings, compact datasets, checkpoints, cached files, old
experiments, and manuscript backups are intentionally not included.

## Layout

```text
code/
  run_experiment.py             WiSig main comparison and ablation
  wisig_ifb_cl_experiment.py    shared WiSig training and evaluation pipeline
  run_lora_xrx.py               LoRa multi-day source cross-receiver experiment
  run_lora_days.py              LoRa cross-day appendix experiment
  prepare_lora_*.py             public LoRa preprocessing
  prepare_paper_tables.py       WiSig table aggregation
  summarize_lora_xrx.py         LoRa multi-day table aggregation
  aggregate_lora_days.py        LoRa cross-day table aggregation
  augmentations.py              signal transforms
  data_utilities.py             compact dataset loader
  losses.py                     VFB and receiver-exchanged SupCon losses
  model_CE_SEI.py               two-branch latent model
  resnet.py                     one-dimensional ResNet backbone
  requirements.txt              Python dependencies
```

## Environment

Python 3.10 or later is recommended. Install the dependencies from the
repository root:

```bash
python -m pip install -r code/requirements.txt
```

The experiments require a CUDA-capable PyTorch installation for practical
runtime. CPU execution is supported for smoke tests and small fold subsets.

## WiSig ManySig

Place the public `ManySig.pkl` file in a local data directory and set
`WISIG_DATA_ROOT` to that directory. The pipeline uses the final manuscript
protocol: leave-one-receiver-out evaluation, one independent validation
receiver, 256 I/Q points, 1000 class-balanced source segments per
receiver-date group, batch size 512, and at most 50 epochs with patience 8.

Run all methods retained in the paper:

```bash
export WISIG_DATA_ROOT=/path/to/wisig
python code/run_experiment.py --method all
```

For a smoke test on one fold and a short run:

```bash
python code/run_experiment.py --method ifb_cl --max-folds 1 --epochs 2
```

The four methods are CE-only, SigMix, VFB-only, and IFB-CL. SigMix is
reproduced with same-label cross-environment pairing, Beta(0.4, 0.4)
interpolation, and 25% mixing probability. Results are written to
`results/wisig/`. Generate the manuscript comparison and ablation tables with:

```bash
python code/prepare_paper_tables.py
```

## RFFP LoRa

The LoRa preprocessing requires the public RFFP recordings and the GaugeRF
SF7 preamble detector. GaugeRF is an external dependency and is not vendored
in this release.

First create the compact two-receiver and multi-day datasets. The commands
below use the 8192-point packet representation and the common 24-transmitter
split used by the paper:

```bash
python code/prepare_lora_dataset.py \
  --canonical-root /path/to/canonical/lora_sigmf_25x2 \
  --output data/lora8192.pkl

PYTHONPATH=/path/to/GaugeRF/src python code/prepare_lora_days.py \
  --root /path/to/RFFP_Diff_Days \
  --output data/lora_days.pkl \
  --output-cfo data/lora_days_cfo.pkl

python code/prepare_lora_xrx.py \
  --days-pkl data/lora_days.pkl \
  --rx-pkl data/lora8192.pkl \
  --out data/lora_xrx.pkl
```

The multi-day source table uses the normalized full-length I/Q packets in
`lora_xrx.pkl`. The cross-day appendix table uses the blind per-packet CFO
corrected packets in `lora_days_cfo.pkl`.

Run the retained LoRa experiments with three seeds:

```bash
export IFB_DATA_ROOT=$PWD/data
export IFB_RESULTS_DIR=$PWD/results/lora

# Two methods x three seeds x two receiver directions.
python code/run_lora_xrx.py 0 0 6 lora_xrx
python code/summarize_lora_xrx.py \
  --results results/lora \
  --output results/tables/lora_xrx_summary.md

# Four methods x three seeds x five held-out days.
python code/run_lora_days.py 0 0 12 lora_days_cfo
python code/aggregate_lora_days.py
```

The first three positional arguments of the LoRa runners are GPU index,
inclusive task start, and exclusive task end. This allows jobs to be split
across machines without changing the experiment code.

## Reproducibility

The repository does not redistribute the WiSig or RFFP raw recordings. The
JSON result files and compiled paper are also kept outside this minimal code
package so that the upload contains no stale or redundant artifacts. Dataset
access, preprocessing assumptions, fold definitions, and reported numbers are
described in the manuscript and its accompanying release audit.
