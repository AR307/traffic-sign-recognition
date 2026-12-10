"""
Live demo server for the traffic-sign models (AIT202 Topic 7).

Serves the browser demo in demo/static/ and a small JSON API that runs the two REAL
final checkpoints (weights/best_cnn.pt and weights/best_myresnet.pt) on REAL images (official GTSRB test set, BelgiumTSC testing set,
or an uploaded photo cropped in the browser). Nothing is simulated: every prediction,
confidence, Grad-CAM map and accuracy comes from a loaded checkpoint.

    python -m demo.server                      # http://127.0.0.1:8765
    python -m demo.server --port 8000 --host 0.0.0.0
    python main.py --web                       # same thing

Only the Python standard library is used for the web part (http.server), so the demo
needs nothing beyond requirements.txt.
"""
import argparse
import base64
import csv
import io
import json
import mimetypes
import os
import random
import re
import sys
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from src.belgium_eval import BELGIUM_TO_GTSRB, load_belgium_samples  # noqa: E402
from src.dataset import NORM_STATS, load_test_samples  # noqa: E402
from src.evaluate import load_checkpoint  # noqa: E402
from src.utils import CLASS_NAMES, NUM_CLASSES, get_device, load_config  # noqa: E402

STATIC_DIR = os.path.join(ROOT, "demo", "static")
CACHE_DIR = os.path.join(ROOT, "demo", ".cache")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
TOPK = 5
# confidence bands for the results page: how sure was a model when it was wrong
CONF_EDGES = [0.0, 0.5, 0.8, 0.95, 0.99, 1.0]

# --------------------------------------------------------------------------- final models
# The demo runs the two checkpoints training selected as final: weights/best_cnn.pt (Role B)
# and weights/best_myresnet.pt (Role D). What each one is comes from the tag src/train.py
# puts in its experiment name; an unknown tag falls back to the experiment name itself.
FINALS = [("cnn", "best_cnn.pt"), ("resnet", "best_myresnet.pt")]
FAMILY_LABEL = {"cnn": ("Final CNN", "最终 CNN"), "resnet": ("Final ResNet", "最终 ResNet")}
FINAL_INFO = {
    "B_finetune": dict(code="B6", en_note="Improved CNN, fine-tuned at lr 1e-4",
                       zh_note="改进版 CNN，以 lr 1e-4 微调"),
    "D_s4_res32_sched": dict(code="D4", en_note="MyResNet-32 with ReduceLROnPlateau",
                             zh_note="MyResNet-32 + 学习率衰减"),
}

TAG_RE = re.compile(r"_((?:B|D)_[A-Za-z0-9_.]+?)_(\d{4}-\d{4})(?:_run(\d+))?$")


def experiment_tag(experiment):
    m = TAG_RE.search(experiment or "")
    return m.group(1) if m else None


def stage_layers(model, cfg):
    """(label, module) for the output of every internal stage, in forward order."""
    if cfg["model"] == "myresnet":
        return [(f"stage {i + 1}", stage[-1].out_relu) for i, stage in enumerate(model.stages)]
    if cfg.get("cnn_variant", "improved") == "baseline":
        return [("conv 1", model.features[1]), ("conv 2", model.features[4]),
                ("conv 3", model.features[7])]
    return [(f"block {i + 1}", block[5]) for i, block in enumerate(model.features)]


def png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- engine
class Engine:
    """Holds the checkpoints, the datasets and the cached input tensors."""

    def __init__(self, data_dir, belgium_dir, weights_dir, results_dir, img_size=48):
        self.device = get_device()
        self.lock = threading.Lock()          # one forward/backward at a time on the GPU
        self.img_size = img_size
        self.data_dir, self.belgium_dir = data_dir, belgium_dir
        self.models = OrderedDict()           # code -> dict(model, cfg, meta)
        self.inputs = OrderedDict()           # input id -> dict(tensor, view, info) (LRU)
        self.eval_state = {"status": "pending", "done": 0, "total": 0, "message": ""}
        self.labels = OrderedDict()           # dataset key -> true labels of the scored images
        self._results = None                  # results-page summary, built once scoring is done
        self._load_models(weights_dir, results_dir)
        self.gtsrb = self._load_gtsrb()
        self.belgium = self._load_belgium()
        self.class_examples = {}
        self.belgium_codes = self._belgium_codes()

    # ---- models
    def _load_models(self, weights_dir, results_dir):
        for family, fname in FINALS:
            path = os.path.join(weights_dir, fname)
            if not os.path.exists(path):
                print(f"Skipping {fname}: not found in {weights_dir}")
                continue
            model, cfg = load_checkpoint(path, self.device)
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            exp = ckpt.get("experiment", os.path.splitext(fname)[0])
            info = FINAL_INFO.get(experiment_tag(exp), {})
            for p in model.parameters():
                p.requires_grad_(True)
            layers = stage_layers(model, cfg)
            run = read_json(os.path.join(results_dir, "runs", f"{exp}.json")) or {}
            belgium = read_json(os.path.join(results_dir, "belgium", f"{exp}_belgium.json")) or {}
            test = read_json(os.path.join(results_dir, "tests", f"{exp}.json")) or {}
            en, zh = FAMILY_LABEL[family]
            code = info.get("code", "B" if family == "cnn" else "D")
            meta = dict(
                code=code, family=family,
                label={"en": en, "zh": zh},
                note={"en": info.get("en_note", exp), "zh": info.get("zh_note", exp)},
                experiment=exp, file=fname,
                params=sum(p.numel() for p in model.parameters()),
                best_val_acc=ckpt.get("best_val_acc"), best_epoch=ckpt.get("epoch"),
                stage_layers=[name for name, _ in layers],
                recorded=dict(belgium_acc=belgium.get("test_acc"), test_acc=test.get("test_acc"),
                              epochs_run=run.get("epochs_run"),
                              train_minutes=run.get("train_minutes")),
                live=dict(gtsrb_acc=None, belgium_acc=None),
            )
            self.models[code] = dict(model=model, cfg=cfg, layers=layers, meta=meta)
            with torch.no_grad():                 # warm-up: cuDNN setup off the first request
                model(torch.zeros(1, 3, cfg["img_size"], cfg["img_size"], device=self.device))
        if not self.models:
            raise SystemExit(f"No best_cnn.pt or best_myresnet.pt in {weights_dir}. Train first (README).")
        print(f"Loaded {len(self.models)} final models on {self.device}: "
              + ", ".join(f"{c} ({m['meta']['experiment']})" for c, m in self.models.items()))

    # ---- datasets
    def _load_gtsrb(self):
        if not os.path.exists(os.path.join(self.data_dir, "GT-final_test.csv")):
            print(f"GTSRB test set not found under {self.data_dir}; samples disabled.")
            return []
        return load_test_samples(self.data_dir)

    def _load_belgium(self):
        if not self.belgium_dir or not os.path.isdir(self.belgium_dir):
            print("BelgiumTSC testing set not found; Belgian samples disabled.")
            return []
        try:
            return load_belgium_samples(self.belgium_dir, strict=False)
        except (OSError, ValueError) as exc:
            print("BelgiumTSC could not be read:", exc)
            return []

    def _belgium_codes(self):
        codes = {}
        path = os.path.join(ROOT, "class_mapping.csv")
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    codes[int(row["belgium_id"])] = row["belgium_code"]
        return codes

    def sample_list(self, source):
        return self.gtsrb if source == "gtsrb" else self.belgium

    def sample_info(self, source, idx):
        s = self.sample_list(source)[idx]
        info = dict(source=source, index=idx, label=s.label, roi=list(s.roi),
                    file=os.path.relpath(s.path, self.data_dir if source == "gtsrb"
                                         else self.belgium_dir).replace("\\", "/"))
        if source == "belgium":
            folder = int(os.path.basename(os.path.dirname(s.path)))
            info["belgium_code"] = self.belgium_codes.get(folder)
        return info

    # ---- preprocessing (identical to src.dataset.build_transforms(train=False))
    def to_tensor(self, img: Image.Image):
        mean, std = NORM_STATS["gtsrb"]
        small = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        x = torch.frombuffer(bytearray(small.tobytes()), dtype=torch.uint8)
        x = x.view(self.img_size, self.img_size, 3).permute(2, 0, 1).float() / 255.0
        x = (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
        return x, small

    def remember(self, x, small, info):
        input_id = f"{int(time.time() * 1000):x}{random.randint(0, 0xfff):03x}"
        self.inputs[input_id] = dict(x=x, small=small, info=info)
        while len(self.inputs) > 48:
            self.inputs.popitem(last=False)
        return input_id

    # ---- inference
    def _forward_cam(self, entry, x, layer_names=None, class_idx=None):
        """Forward + backward once; returns probs, timing and Grad-CAM for chosen layers."""
        model = entry["model"]
        layers = entry["layers"] if layer_names is None else [
            (n, m) for n, m in entry["layers"] if n in layer_names]
        acts, grads, handles = {}, {}, []

        def make_hook(name):
            def hook(_m, _i, out):
                acts[name] = out
                out.register_hook(lambda g, n=name: grads.__setitem__(n, g))
            return hook

        xb = x.unsqueeze(0).to(self.device)
        with torch.no_grad():                         # timed, gradient-free pass
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(xb)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
        for name, module in layers:
            handles.append(module.register_forward_hook(make_hook(name)))
        try:
            model.zero_grad(set_to_none=True)
            logits = model(xb)
            probs = F.softmax(logits.float(), dim=1)[0]
            target = int(probs.argmax()) if class_idx is None else int(class_idx)
            logits[0, target].backward()
        finally:
            for h in handles:
                h.remove()
        cams = []
        for name, _ in layers:
            a, g = acts[name].detach().float(), grads[name].detach().float()
            cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(dim=1))[0]
            peak = float(cam.max())
            cam = cam / (peak + 1e-8) if peak > 0 else cam
            q = (cam * 255).round().clamp(0, 255).to(torch.uint8).cpu()
            cams.append(dict(layer=name, h=int(q.shape[0]), w=int(q.shape[1]),
                             data=base64.b64encode(q.numpy().tobytes()).decode("ascii"),
                             empty=peak <= 0))
        model.zero_grad(set_to_none=True)
        top = probs.topk(TOPK)
        return dict(
            top=[[int(i), round(float(p), 6)] for p, i in zip(top.values.tolist(),
                                                             top.indices.tolist())],
            ms=round(ms, 3), target=target, cams=cams)

    def predict(self, input_id, codes=None):
        item = self.inputs[input_id]
        out = []
        with self.lock:
            for code, entry in self.models.items():
                if codes and code not in codes:
                    continue
                r = self._forward_cam(entry, item["x"])          # Grad-CAM at every layer stage
                out.append(dict(code=code, top=r["top"], ms=r["ms"], target=r["target"],
                                cams=r["cams"]))
        return out

    def explain(self, input_id, code, class_idx=None):
        item = self.inputs[input_id]
        with self.lock:
            r = self._forward_cam(self.models[code], item["x"], None, class_idx)
        return dict(code=code, target=r["target"], top=r["top"], cams=r["cams"])

    # ---- live test-set evaluation (background thread)
    def _dataset_tensor(self, name, samples):
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache = os.path.join(CACHE_DIR, f"{name}_{len(samples)}_{self.img_size}px_u8.pt")
        if os.path.exists(cache):
            return torch.load(cache, weights_only=True)
        rows = []
        for i, s in enumerate(samples):
            img = Image.open(s.path).convert("RGB").crop(s.roi)
            small = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            rows.append(torch.frombuffer(bytearray(small.tobytes()), dtype=torch.uint8)
                        .view(self.img_size, self.img_size, 3).permute(2, 0, 1))
            if i % 1000 == 0:
                self.eval_state["message"] = f"{name}: preparing images {i}/{len(samples)}"
        data = dict(x=torch.stack(rows), y=torch.tensor([s.label for s in samples]))
        torch.save(data, cache)
        return data

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _norm(self):
        mean, std = NORM_STATS["gtsrb"]
        return (torch.tensor(mean, device=self.device).view(1, 3, 1, 1),
                torch.tensor(std, device=self.device).view(1, 3, 1, 1))

    def _evaluate(self, data, key):
        mean, std = self._norm()
        self.labels[key] = data["y"]
        for code, entry in self.models.items():
            preds, confs, top5, seconds = [], [], [], 0.0
            for start in range(0, len(data["x"]), 512):
                xb = data["x"][start:start + 512].to(self.device).float() / 255.0
                yb = data["y"][start:start + 512].to(self.device)
                with self.lock, torch.no_grad():
                    self._sync()
                    t0 = time.perf_counter()
                    prob = F.softmax(entry["model"]((xb - mean) / std), dim=1)
                    self._sync()
                    seconds += time.perf_counter() - t0
                    conf, pred = prob.max(1)
                    hit5 = (prob.topk(TOPK, 1).indices == yb[:, None]).any(1)
                preds.append(pred.cpu())
                confs.append(conf.cpu())
                top5.append(hit5.cpu())
            pred = torch.cat(preds)
            entry.setdefault("preds", {})[key] = pred
            entry.setdefault("evals", {})[key] = dict(
                pred=pred, conf=torch.cat(confs), top5=torch.cat(top5), seconds=seconds)
            acc = float((pred == data["y"]).float().mean())
            entry["meta"]["live"][f"{key}_acc"] = round(acc, 4)
            self.eval_state["done"] += 1

    def _measure_latency(self, data, runs=50):
        """Median time of one forward pass on a single test image (batch of 1)."""
        mean, std = self._norm()
        x = (data["x"][:1].to(self.device).float() / 255.0 - mean) / std
        for entry in self.models.values():
            times = []
            for i in range(runs + 5):
                with self.lock, torch.no_grad():
                    self._sync()
                    t0 = time.perf_counter()
                    entry["model"](x)
                    self._sync()
                    if i >= 5:                    # the first passes warm up the kernels
                        times.append(time.perf_counter() - t0)
            times.sort()
            entry["latency_ms"] = times[len(times) // 2] * 1000

    def run_evaluation(self):
        try:
            jobs = [(n, s) for n, s in (("gtsrb", self.gtsrb), ("belgium", self.belgium)) if s]
            self.eval_state.update(status="running", done=0, total=len(jobs) * len(self.models))
            first = None
            for name, samples in jobs:
                self.eval_state["message"] = f"{name}: preparing images"
                data = self._dataset_tensor(name, samples)
                first = first or data
                self.eval_state["message"] = f"{name}: evaluating checkpoints"
                self._evaluate(data, name)
            if first is not None:
                self.eval_state["message"] = "timing single-image inference"
                self._measure_latency(first)
            self.eval_state.update(status="done", message="")
        except Exception as exc:  # keep the demo usable even if evaluation fails
            self.eval_state.update(status="error", message=str(exc))
            print("Evaluation failed:", exc)

    def results_summary(self):
        """Everything the results page charts, computed from the live scoring of both test sets."""
        if self.eval_state["status"] != "done":
            return dict(ready=False, evaluation=self.eval_state)
        if self._results is not None:
            return self._results
        codes = list(self.models)
        models = []
        for code, entry in self.models.items():
            m = entry["meta"]
            g = entry.get("evals", {}).get("gtsrb")
            models.append(dict(
                code=code, family=m["family"], label=m["label"], params=m["params"],
                best_val_acc=m["best_val_acc"], best_epoch=m["best_epoch"],
                epochs_run=m["recorded"]["epochs_run"], train_minutes=m["recorded"]["train_minutes"],
                file=m["file"], experiment=m["experiment"],
                latency_ms=entry.get("latency_ms"),
                throughput=(len(g["pred"]) / g["seconds"]) if g and g["seconds"] else None))
        datasets = OrderedDict()
        for key, y in self.labels.items():
            ds = dict(n=len(y), per_class_n=torch.bincount(y, minlength=NUM_CLASSES).tolist(), models={})
            right = {}
            for code in codes:
                ev = self.models[code]["evals"][key]
                ok = ev["pred"] == y
                right[code] = ok
                wrong_conf = ev["conf"][~ok]
                hist = []
                for i, (lo, hi) in enumerate(zip(CONF_EDGES, CONF_EDGES[1:])):
                    top = (wrong_conf <= hi) if i == len(CONF_EDGES) - 2 else (wrong_conf < hi)
                    hist.append(int(((wrong_conf >= lo) & top).sum()))
                pairs = {}
                for t, p in zip(y[~ok].tolist(), ev["pred"][~ok].tolist()):
                    pairs[(t, p)] = pairs.get((t, p), 0) + 1
                worst = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
                ds["models"][code] = dict(
                    acc=float(ok.float().mean()), top5=float(ev["top5"].float().mean()),
                    errors=int((~ok).sum()),
                    right_conf_mean=float(ev["conf"][ok].mean()) if ok.any() else None,
                    wrong_conf_hist=hist,
                    per_class_correct=torch.bincount(y[ok], minlength=NUM_CLASSES).tolist(),
                    confusions=[[t, p, c] for (t, p), c in worst])
            if len(codes) == 2:
                a, b = right[codes[0]], right[codes[1]]
                ds["agreement"] = dict(
                    both=int((a & b).sum()), first_only=int((a & ~b).sum()),
                    second_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))
            datasets[key] = ds
        self._results = dict(ready=True, codes=codes, models=models, datasets=datasets,
                             conf_edges=CONF_EDGES)
        return self._results

    def sample_preds(self, source, idx):
        out = {}
        for code, entry in self.models.items():
            p = entry.get("preds", {}).get(source)
            if p is not None:
                out[code] = int(p[idx])
        return out

    # ---- images
    def class_example(self, class_id):
        if class_id in self.class_examples:
            return self.class_examples[class_id]
        folder = os.path.join(self.data_dir, "Final_Training", "Images", f"{class_id:05d}")
        csv_path = os.path.join(folder, f"GT-{class_id:05d}.csv")
        if not os.path.exists(csv_path):
            return None
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        # the largest ROI is the closest, sharpest frame of a track
        row = max(rows, key=lambda r: (int(r["Roi.X2"]) - int(r["Roi.X1"]))
                  * (int(r["Roi.Y2"]) - int(r["Roi.Y1"])))
        roi = tuple(int(row[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
        img = Image.open(os.path.join(folder, row["Filename"])).convert("RGB").crop(roi)
        data = png_bytes(img)
        self.class_examples[class_id] = data
        return data


# --------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    engine: Engine = None
    server_version = "TrafficSignDemo/1.0"

    def log_message(self, fmt, *args):
        if "/api/predict" in self.path or "/api/explain" in self.path:
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    # ---- helpers
    def send_json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, data, ctype, cache=True):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def fail(self, message, status=HTTPStatus.BAD_REQUEST):
        self.send_json({"error": message}, status)

    def read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD_BYTES:
            raise ValueError("Image is too large (25 MB limit).")
        return json.loads(self.rfile.read(length) or b"{}")

    # ---- routes
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/api/meta":
                return self.api_meta()
            if url.path == "/api/status":
                return self.send_json(self.status())
            if url.path == "/api/samples":
                return self.api_samples(q)
            if url.path == "/api/results":
                return self.send_json(self.engine.results_summary())
            m = re.fullmatch(r"/api/image/(gtsrb|belgium)/(\d+)", url.path)
            if m:
                return self.api_sample_image(m.group(1), int(m.group(2)), q.get("crop") == "1")
            m = re.fullmatch(r"/api/class/(\d+)/example", url.path)
            if m:
                data = self.engine.class_example(int(m.group(1)))
                return self.send_bytes(data, "image/png") if data else self.fail(
                    "No training example", HTTPStatus.NOT_FOUND)
            return self.serve_static(url.path)
        except (KeyError, IndexError, ValueError) as exc:
            return self.fail(str(exc))

    def do_POST(self):
        url = urlparse(self.path)
        try:
            body = self.read_body()
            if url.path == "/api/predict":
                return self.api_predict(body)
            if url.path == "/api/explain":
                return self.api_explain(body)
            return self.fail("Unknown endpoint", HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            return self.fail(f"Unknown or expired input: {exc}", HTTPStatus.GONE)
        except (ValueError, OSError) as exc:
            return self.fail(str(exc))

    def status(self):
        e = self.engine
        name = torch.cuda.get_device_name(0) if e.device.type == "cuda" else e.device.type.upper()
        return dict(device=name, device_type=e.device.type, models=len(e.models),
                    evaluation=e.eval_state,
                    datasets=dict(gtsrb=len(e.gtsrb), belgium=len(e.belgium)))

    def api_meta(self):
        e = self.engine
        self.send_json(dict(
            classes=CLASS_NAMES, num_classes=NUM_CLASSES, img_size=e.img_size, topk=TOPK,
            models=[m["meta"] for m in e.models.values()],
            belgium_mapping={str(b): g for b, g in BELGIUM_TO_GTSRB.items()},
            status=self.status()))

    def api_samples(self, q):
        e = self.engine
        source = q.get("source", "gtsrb")
        samples = e.sample_list(source)
        if not samples:
            return self.send_json(dict(source=source, items=[], total=0))
        idx = list(range(len(samples)))
        if q.get("class") not in (None, ""):
            cls = int(q["class"])
            idx = [i for i in idx if samples[i].label == cls]
        flt = q.get("filter", "all")
        if flt != "all":
            finals = list(e.models)
            preds = {c: e.models[c].get("preds", {}).get(source) for c in finals}
            if any(p is None for p in preds.values()):
                return self.send_json(dict(source=source, items=[], total=0, pending=True))
            if flt == "missed":       # at least one final model is wrong
                idx = [i for i in idx if any(int(preds[c][i]) != samples[i].label for c in finals)]
            elif flt == "disagree":   # the two final models give different answers
                idx = [i for i in idx if len({int(preds[c][i]) for c in finals}) > 1]
        rng = random.Random(int(q.get("seed", 0)))
        count = min(int(q.get("count", 24)), 96)
        pick = sorted(rng.sample(idx, min(count, len(idx))))
        items = [e.sample_info(source, i) for i in pick]
        self.send_json(dict(source=source, items=items, total=len(idx)))

    def api_sample_image(self, source, idx, crop):
        s = self.engine.sample_list(source)[idx]
        img = Image.open(s.path).convert("RGB")
        if crop:
            img = img.crop(s.roi)
        self.send_bytes(png_bytes(img), "image/png")

    def api_predict(self, body):
        e = self.engine
        if "input_id" in body:
            input_id = body["input_id"]
            item = e.inputs[input_id]
        elif "sample" in body:
            source, idx = body["sample"]["source"], int(body["sample"]["index"])
            s = e.sample_list(source)[idx]
            img = Image.open(s.path).convert("RGB")
            x, small = e.to_tensor(img.crop(s.roi))
            info = e.sample_info(source, idx)
            info.update(width=img.width, height=img.height, crop=list(s.roi),
                        recorded=e.sample_preds(source, idx))
            input_id = e.remember(x, small, info)
            item = e.inputs[input_id]
        elif "image" in body:
            raw = body["image"].split(",", 1)[-1]
            img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
            box = body.get("crop") or [0, 0, img.width, img.height]
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            x1, y1 = max(0, min(x1, img.width - 1)), max(0, min(y1, img.height - 1))
            x2, y2 = max(x1 + 1, min(x2, img.width)), max(y1 + 1, min(y2, img.height))
            x, small = e.to_tensor(img.crop((x1, y1, x2, y2)))
            label = body.get("label")
            info = dict(source="upload", label=int(label) if label not in (None, "") else None,
                        width=img.width, height=img.height, crop=[x1, y1, x2, y2],
                        name=body.get("name"))
            input_id = e.remember(x, small, info)
            item = e.inputs[input_id]
        else:
            raise ValueError("Send a sample, an image or an input_id.")
        t0 = time.perf_counter()
        results = e.predict(input_id, body.get("models"))
        self.send_json(dict(input_id=input_id, input=item["info"],
                            model_view=png_data_url(item["small"]), results=results,
                            total_ms=round((time.perf_counter() - t0) * 1000, 1)))

    def api_explain(self, body):
        code = body["model"]
        if code not in self.engine.models:
            raise ValueError(f"Unknown model {code}")
        cls = body.get("class")
        self.send_json(self.engine.explain(body["input_id"], code,
                                           None if cls in (None, "") else int(cls)))

    def serve_static(self, path):
        rel = unquote(path).strip("/") or "index.html"
        full = os.path.realpath(os.path.join(STATIC_DIR, rel))
        if not full.startswith(os.path.realpath(STATIC_DIR)) or not os.path.isfile(full):
            return self.fail("Not found", HTTPStatus.NOT_FOUND)
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        with open(full, "rb") as f:
            self.send_bytes(f.read(), ctype, cache=False)


def first_existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return paths[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Traffic-sign live demo (real checkpoints)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    parser.add_argument("--data_dir", help="GTSRB folder (default: config data_dir, then ../data/GTSRB)")
    parser.add_argument("--belgium_dir", help="BelgiumTSC Testing folder")
    parser.add_argument("--weights_dir", default=os.path.join(ROOT, "weights"))
    parser.add_argument("--no_eval", action="store_true", help="skip the live test-set evaluation")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    parent = os.path.dirname(ROOT)
    gtsrb_candidates = [os.path.join(ROOT, cfg["data_dir"]), os.path.join(parent, "data", "GTSRB")]
    data_dir = args.data_dir or next(
        (d for d in gtsrb_candidates if os.path.exists(os.path.join(d, "GT-final_test.csv"))),
        gtsrb_candidates[0])
    belgium_dir = args.belgium_dir or first_existing(
        os.path.join(ROOT, "data", "BelgiumTSC", "Testing"),
        os.path.join(parent, "data", "BelgiumTSC", "Testing"))
    torch.backends.cudnn.benchmark = False

    engine = Engine(data_dir, belgium_dir, args.weights_dir, os.path.join(ROOT, "results"),
                    cfg.get("img_size", 48))
    Handler.engine = engine
    if not args.no_eval:
        threading.Thread(target=engine.run_evaluation, daemon=True).start()
    else:
        engine.eval_state.update(status="skipped")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Demo ready: http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
