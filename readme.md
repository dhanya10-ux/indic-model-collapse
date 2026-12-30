# Does Model Collapse Hit Indian Languages First?

A controlled recursive-training experiment on **English, Hindi, Marathi and Telugu**. ADNN course project, Mahindra University.

**Team:** Dandu Ashish Varma, Jandhyala Dhanya, Lohith, Siddharth

## What we did
Each language got the same 2 million words of cleaned Wikipedia and the same model (Qwen2.5-0.5B, full fine-tuning). We trained it on its own generated text for five generations and measured bits per character (BPC) on the parallel FLORES+ test set. Higher BPC is worse.

## Key results

![BPC change per generation](results/final/fig1_collapse_curves.png)

| Language | Replace: BPC rise per generation | Accumulate: BPC rise per generation |
|---|---|---|
| English | 5.1% | 1.8% |
| Hindi | 40.1% | 1.6% |
| Marathi | 43.3% | 1.5% |
| Telugu | 49.5% | 3.0% |

- **Replace** (synthetic text only): the Indian languages degraded much faster than English.
- **Accumulate** (real data kept): no language differed significantly from English.
- A control retrained on fresh real data (English, Telugu) stayed flat.
- The text stayed in its native script, while rare word forms were lost.

These results come from one seed and one small model. A fixed 128-token generation length gives high-fertility languages fewer words, which may explain part of the gap.

## Repository layout
```
src/collapse/   pipeline and command-line interface
scripts/        setup and SLURM job scripts
configs/        frozen hyperparameters and queue order
tests/          unit tests
analysis/       final rates and figures
results/        saved metrics and figures
paper/          course paper source
docs/           code guide, cleaning rules, licences
```

## Reproduce
Needs a CUDA 12.x GPU and a Hugging Face account that has accepted the FLORES+ terms.

```bash
bash scripts/setup_env.sh && source .venv/bin/activate
huggingface-cli login
bash scripts/get_lid_models.sh
python -m collapse.cli smoke                        # optional toy run on CPU
python -m collapse.cli prepare --langs en,hi,mr,te
python -m collapse.cli queue --member all --keep-going --results results_gpu1 --cache cache_gpu1
bash scripts/report_now.sh
python analysis/assemble.py && python analysis/figures.py
```
The frozen settings are already in `configs/hparams_A.json`. See `RUN_ON_DGX.md` for cluster use.

## Not completed
Real/synthetic mixing ratios, from-scratch training and the tokenizer sweep, a second seed, several ablations and human review of the generated text. The Telugu temperature-0.7 run is included up to generation 3.

## Data and licences
Wikipedia and FLORES+ data are not included; `prepare` rebuilds them. Do not redistribute FLORES+. See `docs/LICENCES.md`.

## AI assistance
An AI assistant (Claude, Anthropic) helped write the code, scripts and documentation drafts. The team ran, monitored and debugged the experiments.
