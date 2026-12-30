# TDPP

PyTorch implementation of **Routing Observed Cues via Topology-Distilled Prompt Propagation for Incomplete Multi-View Clustering**.

TDPP learns from observed views with a teacher network. The student uses teacher prototypes to pass information between views and learns to preserve neighborhood relationships among samples.

This release includes a runnable Fashion experiment with 10,000 samples, three views and ten classes. The missing ratio is 20% and the random seed is 42.

## Setup

Use Python 3.11 and a CUDA-enabled build of PyTorch compatible with your GPU. Run the following commands from the project root.

If you cloned the repository, fetch the dataset and checkpoint with Git LFS. Skip this step if you extracted the full archive.

```bash
git lfs pull
```

Install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

| File | Contents |
| --- | --- |
| `datasets/Fashion.mat` | Three feature views and class labels |
| `configs/Fashion.json` | Model architecture and training settings |
| `weights/Fashion/rate_0.2/seed_42/student_final.pt` | Trained student, teacher prototypes and observation mask |

## Evaluate the pretrained model

```bash
python run.py eval
```

The bundled student checkpoint produced the following scores at epoch 150 with an inference batch size of 256.

| Dataset | Missing ratio | ACC (%) | NMI (%) | ARI (%) |
| --- | ---: | ---: | ---: | ---: |
| Fashion | 20% | 97.95 | 95.05 | 95.55 |

The command prints the scores and saves them to `outputs/eval/Fashion/rate_0.2/seed_42/batch_256.json`.

## Train from scratch

```bash
python run.py train
```

The teacher and student each train for 150 epochs using the same observation mask and a batch size of 256. The student starts from the teacher encoder weights averaged over the final three teacher epochs.

Training saves the checkpoints and evaluation history under `outputs/train/Fashion/rate_0.2/seed_42/`. The file `scores.json` reports mean student scores over epochs 148–150.

To evaluate the newly trained student at epoch 150, run

```bash
python run.py eval --weights outputs/train
```
