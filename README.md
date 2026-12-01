# IFB-CL

PyTorch implementation of **Reliable Specific Emitter Identification via Invariant Feature Bottleneck and Receiver-Exchanged Contrastive Learning**.

**IFB-CL** (`ifbcl`) learns a transmitter fingerprint and an auxiliary representation in separate encoders. During WiSig training, the model adds an auxiliary feature from a different source receiver to the fingerprint latent before contrastive projection. At inference, it uses only the fingerprint encoder, its mean head and the transmitter classifier. **IFB-CL (shared)** (`ifbcl_shared`) is the shared-backbone control.

Use a new output directory for training. The evaluation script can also read older results, where `ifbcl_decoupled` named the current IFB-CL model and `ifbcl` named the shared control.

## Setup

Use Python 3.9 to 3.11. The reported runs used Python 3.9, PyTorch 2.8 and CUDA 12.8. Install the CUDA build of PyTorch for GPU training, then the remaining dependencies.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## WiSig

Download the non-equalized ManySig subset and place `ManySig.pkl` under `data/`. The loader expects the original transmitter, receiver and date ordering. [WiSig dataset](https://cores.ee.ucla.edu/downloads/datasets/wisig/)

```bash
python code/wisig.py --data data/ManySig.pkl --output-dir runs/wisig --methods ifbcl
python code/evaluate.py wisig --runs runs/wisig --output results/wisig
```

The default run covers 12 held-out receivers and seeds 42, 142 and 242. The first remaining receiver supplies validation data. Each source receiver-date group contributes up to 1,000 class-balanced training segments. All methods train for 50 epochs and retain the earliest checkpoint attaining the lowest validation cross-entropy. Export the fingerprint-only classifier with `--save-model`. Load the resulting file with `torch.jit.load` and supply preprocessed I/Q of shape `[batch, 2, 256]`.

| Comparison | Values for `--methods` |
| --- | --- |
| Main methods | `ce sigmix supcon dann coral ifbcl_shared ifbcl` |
| Bottleneck and exchange controls | `vfb vfb_supcon resupcon ifbcl_shared_crossrx ifbcl_uniform ifbcl_no_vfb` |
| Additional bottleneck weights | `ifbcl_vfb_0.0001 ifbcl_vfb_0.0005 ifbcl_vfb_0.005 ifbcl_vfb_0.01` |

Use one output directory for the methods to be compared. To check the installation on one fold, add `--smoke --seeds 42 --epochs 1` and choose a separate output directory. GPU-resident augmentation is enabled for the seven exchange and sensitivity controls that used it. Set `WISIG_GPU_PIPELINE=0` to use the host data loader for these controls.

The evaluation command checks the saved logits and requires all 36 runs for each included method. It averages the three seeds within each receiver before computing receiver-level SDs and paired statistics. The direct and conservative confidence rules use source-validation predictions to choose their thresholds. Oracle coverage is calculated separately using held-out labels. The seven-method WiSig comparison reports 92.1% mean accuracy, 3.9 percentage points receiver SD and 0.020 mean AURC for IFB-CL.

## LoRa

Use the indoor multi-day and two-receiver recordings from the [Oregon State RFFP dataset](https://research.engr.oregonstate.edu/hamdaoui/datasets). The experiments use the 24 common transmitters (IDs 1 to 25, excluding 9) and eight-symbol SF7 preambles sampled at 1 MS/s.

For raw conversion, make the [GaugeRF detector](https://github.com/ykgao-lab/GaugeRF/blob/5d2d96bf99e9af5be6751f98e85fc747e6f3e772/src/gaugerf/signal/lora_detection.py) available on `PYTHONPATH` by adding its `src` directory. Generate the two-receiver canonical I/Q shards with the upstream [LoRa preparation script and configuration](https://github.com/ykgao-lab/GaugeRF/blob/5d2d96bf99e9af5be6751f98e85fc747e6f3e772/scripts/prepare_lora.sh). With those shards and the five `Day*` folders under `data/Diff_Days_Indoor/`, run:

```bash
python code/prepare_lora.py days --root data/Diff_Days_Indoor --output data/lora_days.pkl --output-cfo data/lora_days_cfo.pkl
python code/prepare_lora.py receivers --canonical-root data/canonical/lora_sigmf_25x2 --output data/lora8192.pkl
python code/prepare_lora.py merge --days data/lora_days.pkl --receivers data/lora8192.pkl --output data/lora_xrx.pkl
```

Training accepts these compact files directly. Load only pickles obtained from a trusted source. For one seed:

```bash
python code/lora.py --task xrx --data data/lora_xrx.pkl --method ifbcl --seed 42 --output-dir runs/lora
python code/lora.py --task days --data data/lora_days.pkl --method ifbcl --seed 42 --output-dir runs/lora
python code/lora.py --task days --data data/lora_days_cfo.pkl --method ifbcl --seed 42 --output-dir runs/lora
```

Repeat with `--seed 142` and `--seed 242`, then run `python code/evaluate.py lora --runs runs/lora --output results/lora`. Keep the compact filenames shown above so the five cross-day folds are grouped correctly.

| LoRa setting | Training options |
| --- | --- |
| Full receiver transfer in both directions | `--task xrx --regime full` |
| Shared-day controls | `--task xrx --regime same-day` or `--regime matched-day` |
| Matched six-day source | `--task xrx --regime matched-multiday --direction forward` |
| Five-day leave-one-day-out | `--task days` on either five-day file |

LoRa uses a transmitter-stratified source validation split and early stopping with patience eight, up to 50 epochs. Source capture days supply domain labels. For a single source day, IFB-CL disables the domain-classification loss, shuffles donors uniformly and uses all same-transmitter positives. Multi-day batches without a feasible cross-domain permutation also use uniform shuffling and all same-transmitter positives, with the domain-classification loss still active. Source-only DANN and Deep CORAL require at least two source days.

## Code

`model.py`, `ifbcl.py` and `objectives.py` define the architecture and losses. `data.py`, `gpu_loader.py` and `prepare_lora.py` handle inputs. `train.py` serves both dataset runners. `probes.py` and `evaluate.py` implement the branch diagnostics, calibration and statistical comparisons.
