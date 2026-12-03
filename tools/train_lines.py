"""Train one of glyphly's own line recognizers (not shipped; run by maintainers with torch):

    python tools/train_lines.py arabic            -> bench/data/lines/<script>_lines.onnx

Data: bench/data/lines/<script>/*.png + labels.json (tools/line_data.py). The model reads
the same input as glyphly's other line models (48 px high, any width, BGR in [-1, 1]) and
gives the same output (per column step, a probability for the CTC blank, each character
and a space), with its characters in the ONNX metadata ("character"), so it drops into
SCRIPT_MODELS unchanged. Right-to-left labels are written in visual order (as the image is
read left to right) with glyphly's own logical_order, which the engine reverses back.

Network: a convolutional stack that brings a line down to one row (column steps of 4 px),
two bidirectional LSTM layers and a linear layer (CRNN with CTC). A checkpoint is saved
after every epoch, so a stopped run resumes.
"""

from __future__ import annotations

import io
import json
import math
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from glyphly.engine import logical_order  # noqa: E402

DATA = ROOT / "bench" / "data" / "lines"
HEIGHT = 48
MAX_W = 1600
MIN_COUNT = 5  # characters seen fewer times are left out (lines holding them are skipped)
# a CUDA graphics card when there is one (e.g. a free Kaggle or Colab notebook), else the CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_input(img: Image.Image) -> np.ndarray:
    """Gray line image -> (3, 48, W) in [-1, 1], as glyphly's recognize._prepare."""
    g = img.convert("L")
    w = max(8, min(MAX_W, math.ceil(HEIGHT * g.width / max(1, g.height))))
    a = np.asarray(g.resize((w, HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    x = (a - 0.5) / 0.5
    return np.repeat(x[None], 3, axis=0)


def augment(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.convert("L")
    if rng.random() < 0.5:  # uneven margins
        w, h = img.size
        m = [rng.randint(0, h // 5) for _ in range(4)]
        img = img.crop((m[0], m[1], w - m[2], h - m[3])) if w > h else img
    if rng.random() < 0.35:  # low-resolution scan
        f = rng.uniform(0.35, 0.8)
        img = img.resize((max(8, int(img.width * f)), max(8, int(img.height * f)))).resize(img.size)
    if rng.random() < 0.3:  # ink spread or thin print
        img = img.filter(
            ImageFilter.MinFilter(3) if rng.random() < 0.5 else ImageFilter.MaxFilter(3)
        )
    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.3)))
    if rng.random() < 0.3:
        img = img.rotate(rng.uniform(-2, 2), expand=True, fillcolor=255)
    a = np.asarray(img, dtype=np.float32)
    if rng.random() < 0.6:  # faded ink, yellowed or grey paper
        lo, hi = rng.uniform(0, 110), rng.uniform(150, 255)
        a = lo + a / 255.0 * (hi - lo)
    if rng.random() < 0.4:
        a = a + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(3, 20), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.3:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(20, 70))
        img = Image.open(io.BytesIO(buf.getvalue()))
    return img


class LineNet(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()

        def conv(i: int, o: int) -> list[nn.Module]:
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]

        self.cnn = nn.Sequential(
            *conv(1, 64), nn.MaxPool2d((2, 2)),                       # 24 x W/2
            *conv(64, 128), nn.MaxPool2d((2, 2)),                     # 12 x W/4
            *conv(128, 192), *conv(192, 192), nn.MaxPool2d((2, 1)),   # 6
            *conv(192, 256), *conv(256, 256), nn.MaxPool2d((2, 1)),   # 3
            nn.Conv2d(256, 256, (3, 1), bias=False), nn.BatchNorm2d(256), nn.ReLU(),  # 1
        )  # fmt: skip
        self.rnn = nn.LSTM(
            256, 192, num_layers=2, bidirectional=True, batch_first=True, dropout=0.15
        )
        self.fc = nn.Linear(384, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 3, 48, W) -> (B, W/4, C) probs
        g = x.mean(dim=1, keepdim=True)
        f = self.cnn(g).squeeze(2).transpose(1, 2)
        f, _ = self.rnn(f)
        return self.fc(f).softmax(-1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        g = x.mean(dim=1, keepdim=True)
        f = self.cnn(g).squeeze(2).transpose(1, 2)
        f, _ = self.rnn(f)
        return self.fc(f)


def load(script: str) -> tuple[list[tuple[Path, str]], list[str]]:
    folder = DATA / script
    labels = json.loads((folder / "labels.json").read_text("utf-8"))
    # Right-to-left scripts (Arabic, Hebrew) are told by their letters, not by a list: a
    # Hebrew model trained on labels in reading order (not visual order) learned nothing.
    letters = [c for t in labels.values() for c in t if c.isalpha()]
    rtl = sum(unicodedata.bidirectional(c) in ("R", "AL") for c in letters) > len(letters) / 3
    print(f"{script}: {'right-to-left' if rtl else 'left-to-right'} labels", flush=True)
    items = []
    for name, text in labels.items():
        visual = "".join(logical_order(list(text))) if rtl else text
        items.append((folder / name, visual))
    counts = Counter(c for _, t in items for c in t if c != " ")
    chars = sorted(c for c, n in counts.items() if n >= MIN_COUNT)
    keep = set(chars) | {" "}
    items = [(p, t) for p, t in items if t.strip() and set(t) <= keep]
    return items, chars


# Batches hold at most this many characters in all (about 20 px of image each), so a batch
# of long lines stays as light in memory as a batch of short ones.
BATCH_CHARS = 700


def batches(items: list, size: int, rng: random.Random) -> list[list]:
    """Batches of similar width (by text length), at most ``size`` lines and BATCH_CHARS
    characters each, shuffled."""
    items = sorted(items, key=lambda it: len(it[1]) + rng.random() * 6)
    out: list[list] = []
    cur: list = []
    for it in items:
        longest = max([len(t) for _, t in cur] + [len(it[1])])
        if cur and (len(cur) >= size or longest * (len(cur) + 1) > BATCH_CHARS):
            out.append(cur)
            cur = []
        cur.append(it)
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def collate(batch, index, rng: random.Random | None):
    xs = [to_input(augment(Image.open(p), rng) if rng else Image.open(p)) for p, _ in batch]
    width = max(x.shape[2] for x in xs)
    x = np.zeros((len(xs), 3, HEIGHT, width), dtype=np.float32)  # padding 0, as glyphly does
    for i, a in enumerate(xs):
        x[i, :, :, : a.shape[2]] = a
    targets = [torch.tensor([index[c] for c in t]) for _, t in batch]
    steps = torch.tensor([math.ceil(a.shape[2] / 4) for a in xs])
    return torch.from_numpy(x), targets, steps


def greedy(probs: torch.Tensor, alphabet: list[str]) -> str:
    out, prev = [], -1
    for k in probs.argmax(-1).tolist():
        if k != prev and k != 0:
            out.append(alphabet[k])
        prev = k
    return "".join(out)


def cer(a: str, b: str) -> float:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(b))


def main(script: str, epochs: int = 12, batch_size: int = 24) -> None:
    torch.manual_seed(0)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
    rng = random.Random(0)
    items, chars = load(script)
    alphabet = ["", *chars, " "]  # blank, characters, space last (glyphly's charset())
    index = {c: i for i, c in enumerate(alphabet)}
    rng.shuffle(items)
    n_val = max(200, len(items) // 40)
    val, train = items[:n_val], items[n_val:]
    print(f"{len(chars)} characters, {len(train)} train lines, {len(val)} val", flush=True)

    model = LineNet(len(alphabet)).to(DEVICE)
    print(f"training on {DEVICE}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps_per_epoch = len(batches(train, batch_size, random.Random(0)))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 1e-3, total_steps=epochs * steps_per_epoch, pct_start=0.15
    )
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    ckpt = DATA / f"{script}_lines.ckpt"
    start, skip = 0, 0
    if ckpt.exists():
        st = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        if st["alphabet"] == alphabet:
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            start, skip = st["epoch"], st.get("batch", 0)
            print(f"resuming at epoch {start + 1}, batch {skip}", flush=True)
    for epoch in range(start, epochs):
        model.train()
        erng = random.Random(1000 + epoch)
        total, n = 0.0, 0
        for b, batch in enumerate(batches(train, batch_size, erng)):
            if b < skip:  # resumed mid-epoch: these batches were done
                continue
            x, targets, steps = collate(batch, index, erng)
            logp = model.logits(x.to(DEVICE)).log_softmax(-1).transpose(0, 1)  # (T, B, C)
            tl = torch.tensor([len(t) for t in targets], device=DEVICE)
            steps = steps.clamp(max=logp.shape[0]).to(DEVICE)
            loss = ctc(logp, torch.cat(targets).to(DEVICE), steps, tl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched.last_epoch + 1 < sched.total_steps:  # a resumed run can be a step over
                sched.step()
            total += float(loss.detach()) * len(batch)
            n += len(batch)
            if b % 100 == 0:
                print(
                    f"  epoch {epoch + 1} batch {b}/{steps_per_epoch} loss {total / max(1, n):.3f}",
                    flush=True,
                )
            if b % 100 == 99:  # mid-epoch checkpoint: a stopped run loses minutes, not an epoch
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "epoch": epoch, "batch": b + 1,
                            "alphabet": alphabet}, ckpt)  # fmt: skip
        skip = 0
        model.eval()
        errs = []
        with torch.no_grad():
            for batch in [val[i : i + 32] for i in range(0, len(val), 32)]:
                x, _, steps = collate(batch, index, None)
                probs = model(x.to(DEVICE)).cpu()
                for k, (_, t) in enumerate(batch):
                    errs.append(cer(greedy(probs[k, : int(steps[k])], alphabet), t))
        print(
            f"epoch {epoch + 1}: loss {total / max(1, n):.3f}, val CER {100 * np.mean(errs):.2f}%",
            flush=True,
        )
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch + 1,
                    "alphabet": alphabet}, ckpt)  # fmt: skip

    out = DATA / f"{script}_lines.onnx"
    model = model.cpu().eval()
    torch.onnx.export(
        model, (torch.zeros(1, 3, HEIGHT, 320),), str(out), dynamo=False, opset_version=17,
        input_names=["x"], output_names=["probs"],
        dynamic_axes={"x": {0: "batch", 3: "width"}, "probs": {0: "batch", 1: "steps"}},
    )  # fmt: skip
    import onnx

    m = onnx.load(str(out))
    tag = json.dumps({"kind": "ctc_line", "script": script})
    for key, value in (("character", "\n".join(chars)), ("glyphly", tag)):
        meta = m.metadata_props.add()
        meta.key, meta.value = key, value
    onnx.save(m, str(out))
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
