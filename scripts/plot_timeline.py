"""Render assets/timeline.svg from data/timeline.csv (stdlib only)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
steps = {}
for r in csv.DictReader(open(ROOT / "data/timeline.csv")):
    steps.setdefault(r["step"], []).append((int(r["tokens"]), float(r["ms"])))
labels = {"generic paths": "It loads", "fused MoE": "+ fused MoE", "dense K8 attention": "+ dense K8 attention",
          "merged projections, PLE, WIDE8=0": "+ merged projections, PLE", "board in performance mode": "+ performance mode",
          "two-stage draft head": "+ two-stage draft head"}
vals = [(labels[s], 1000 * sum(n for n, _ in v) / sum(m for _, m in v)) for s, v in steps.items()]

W, left, right, top, row, bar, vmax = 640, 190, 56, 62, 34, 20, 70
H = top + row * len(vals) + 34
x = lambda v: left + (W - left - right) * v / vmax
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
       'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
       f'aria-label="Qwen4-35B-A3B generation speed after each step, from {vals[0][1]:.1f} to {vals[-1][1]:.1f} tokens per second">',
       "<style>.bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.base{stroke:#8a8983}.bar{fill:#b4b2a9}.best{fill:#2a78d6}"
       "@media (prefers-color-scheme: dark){.bg{fill:#1a1a19}.t1{fill:#ffffff}.t2{fill:#c3c2b7}.base{stroke:#6b6a64}"
       ".bar{fill:#5f5e58}.best{fill:#3987e5}}</style>",
       f'<rect class="bg" width="{W}" height="{H}" rx="8"/>',
       '<text class="t1" x="16" y="25" font-size="15" font-weight="600">Same model, same three prompts, same computer</text>',
       '<text class="t2" x="16" y="44" font-size="12">Qwen4-35B-A3B 4.17 bpw EXL3 · Ryzen AI Max+ 395 · one session · tokens/s, cumulative steps</text>']
for i, (name, v) in enumerate(vals):
    y, last = top + row * i, i == len(vals) - 1
    out += [f'<text class="t1" x="{left - 10}" y="{y + 15}" font-size="12" text-anchor="end">{name}</text>',
            f'<path class="{"best" if last else "bar"}" d="M{left},{y} H{x(v) - 4:.1f} q4,0 4,4 V{y + bar - 4} q0,4 -4,4 H{left} Z"><title>{name}: {v:.1f} tok/s</title></path>',
            f'<text class="t1" x="{x(v) + 7:.1f}" y="{y + 15}" font-size="12" font-weight="{600 if last else 400}">{v:.1f}</text>']
out += [f'<line class="base" x1="{left}" x2="{left}" y1="{top - 6}" y2="{top + row * len(vals) - 8}"/>',
        f'<text class="t2" x="16" y="{H - 12}" font-size="11">512 tokens per prompt, thinking off, temperature 0. One run per step, four for the last.</text>', "</svg>"]
(ROOT / "assets").mkdir(exist_ok=True)
(ROOT / "assets/timeline.svg").write_text("\n".join(out) + "\n")
print([(n, round(v, 1)) for n, v in vals])
