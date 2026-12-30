import argparse
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from scipy.io import loadmat
import teacher
import student
from config import Config
from models import multiview_models
from evaluate import evaluate_model
from protocol import make_run_datasets, seed_everything

ROOT = Path(__file__).resolve().parent
METRICS = ("acc", "nmi", "ari")


def inputs():
    mat = loadmat(ROOT / "datasets" / "Fashion.mat")
    y = mat["Y"].reshape(-1).astype(np.int64)
    return ([mat[f"X{i}"].reshape(len(y), -1).astype("f") for i in (1, 2, 3)], y)


def restore(path, net, data):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.equal(state["missing_mask"], data.missing_mask):
        raise ValueError(f"Mask mismatch: {path}")
    net.load_state_dict(state["state_dict"])
    net.eval()
    return [p.cuda() for p in state["prototypes"]]


def save(path, net, prototypes, data, epoch):
    torch.save(
        dict(
            state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
            prototypes=[p.detach().cpu() for p in prototypes],
            missing_mask=data.missing_mask.cpu(),
            epoch=epoch,
        ),
        path,
    )


def run(args, d, r, s):
    c = Config(
        **json.loads((ROOT / "configs" / f"{d}.json").read_text()),
        seed=s,
        missing_rate=r,
    )
    key = Path(d) / f"rate_{r:g}" / f"seed_{s}"
    source = ROOT / args.weights / key
    out = ROOT / "outputs" / args.mode / key
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(c.device)
    seed_everything(s)
    train_data, data, _, _ = make_run_datasets(c, *inputs(), s)
    with multiview_models():
        if args.mode == "eval":
            model = student.Student(c).cuda()
            proto = restore(source / "student_final.pt", model, data)
            scores = evaluate_model(
                model, data, device, c.n_classes, c.n_views, proto, batch_size=256
            )
            result = {k: 100 * float(scores[k]) for k in METRICS}
        else:
            seed_everything(s)
            mentor = teacher.train_teacher(c, train_data, None, train_data, device)
            proto = [
                mentor.prototypes.get_prototypes(i).detach().clone()
                for i in range(c.n_views)
            ]
            save(out / "teacher_last3avg.pt", mentor, proto, data, c.teacher_epochs)
            seed_everything(s)
            model = student.train_student(c, data, mentor, data, device)
            save(out / "student_final.pt", model, proto, data, c.student_epochs)
            (out / "history.json").write_text(
                json.dumps(model.evaluation_history, indent=2)
            )
            result = {
                k: 100 * float(np.mean([x[k] for x in model.last_epoch_metrics]))
                for k in METRICS
            }
    name = "batch_256" if args.mode == "eval" else "scores"
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["eval", "train"])
    parser.add_argument("--weights", default="weights")
    torch.set_num_threads(2)
    print(run(parser.parse_args(), "Fashion", 0.2, 42))
