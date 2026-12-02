#!/usr/bin/env python3
"""Merge cvlite_bench TSV runs (see tests/bench_run.sh) into a markdown report.

    python3 tests/bench_report.py <run_dir> [<override_run_dir> ...] [--env env.md] [--notes notes.md] > docs/benchmark_x86_64.md

<run_dir> contains r<N>_1T.tsv and r<N>_MT.tsv files. Times of repeated runs are averaged;
cases whose repetitions differ by more than 15% are listed at the end.
"""
import glob
import math
import os
import re
import sys
from collections import OrderedDict, defaultdict


def load(path):
    rows = OrderedDict()
    for line in open(path, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 6:
            continue
        group, name, ocv, ocvn, lite, same = f[:6]
        note = f[6] if len(f) > 6 else ""
        rows[(group, name)] = dict(ocv=float(ocv), ocvn=float(ocvn), lite=float(lite), same=same, note=note)
    return rows


def ratio_text(lite, ocv):
    if ocv <= 0 or lite <= 0:
        return "-"
    r = lite / ocv
    if 0.95 <= r <= 1.05:
        return "≈ same"
    return f"{r:.1f}x slower" if r > 1 else f"{1 / r:.1f}x faster"


def fmt(ms):
    if ms < 0.01:
        return f"{ms * 1000:.2f} µs"
    if ms < 1:
        return f"{ms:.3f}"
    if ms < 100:
        return f"{ms:.2f}"
    return f"{ms:.0f}"


def main():
    # run directories: the first one is the full run; later ones (e.g. a --filter re-run of one
    # function) override the rows they contain, repetition by repetition
    run_dirs = [a for a in sys.argv[1:] if not a.startswith("--") and os.path.isdir(a)]
    env = ""
    if "--env" in sys.argv:
        env = open(sys.argv[sys.argv.index("--env") + 1], encoding="utf-8").read()
    notes = ""
    if "--notes" in sys.argv:
        notes = open(sys.argv[sys.argv.index("--notes") + 1], encoding="utf-8").read()
    runs = {"1T": [], "MT": []}
    for mode in runs:
        for p in sorted(glob.glob(os.path.join(run_dirs[0], f"r*_{mode}.tsv"))):
            runs[mode].append(load(p))
        for extra in run_dirs[1:]:
            for i, p in enumerate(sorted(glob.glob(os.path.join(extra, f"r*_{mode}.tsv")))):
                if i < len(runs[mode]):
                    runs[mode][i].update(load(p))
    if not runs["1T"] or not runs["MT"]:
        sys.exit("need r*_1T.tsv and r*_MT.tsv")

    def avg(mode, key, field):
        # median over the repeated runs (= mean for two runs)
        vals = sorted(r[key][field] for r in runs[mode] if key in r)
        if not vals:
            return -1
        n = len(vals)
        return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])

    keys = list(runs["1T"][0].keys())
    unstable = []
    for mode in runs:
        for key in keys:
            for field in ("ocv", "lite"):
                vals = [r[key][field] for r in runs[mode] if key in r]
                if len(vals) > 1 and min(vals) > 0.005 and max(vals) / min(vals) > 1.15:
                    unstable.append((mode, key, field, vals))

    groups = OrderedDict()
    for key in keys:
        groups.setdefault(key[0], []).append(key)

    out = []
    out.append("# cvlite vs OpenCV 4.14.0 — speed (x86-64)\n")
    out.append(env.strip() + "\n" if env else "")
    out.append("Every row runs OpenCV and cvlite on the same input; *same output* is checked after timing "
               "(exact element-wise comparison; `=OpenCV w/o IPP` means cvlite equals OpenCV's own code and differs only "
               "where x86 OpenCV hands the call to Intel IPP). Times are medians in ms (≥15 runs and ≥0.3 s per measurement, "
               f"median of {len(runs['1T'])} independent runs on an otherwise idle machine). Ratio = cvlite time / OpenCV time.\n")

    # summary
    out.append("## Summary (geometric mean of cvlite/OpenCV time per function)\n")
    out.append("| function | cases | 1 thread | default threads | vs OpenCV without IPP (1 thread) | same output |")
    out.append("|---|---:|---|---|---|---|")
    for g, ks in groups.items():
        def gm(mode, field):
            logs = []
            for k in ks:
                o, l = avg(mode, k, field), avg(mode, k, "lite")
                if o > 0 and l > 0:
                    logs.append(math.log(l / o))
            return math.exp(sum(logs) / len(logs)) if logs else -1
        r1, rm, rn = gm("1T", "ocv"), gm("MT", "ocv"), gm("1T", "ocvn")
        sames = [runs["1T"][0][k]["same"] for k in ks if runs["1T"][0][k]["same"] != "n/a"]
        ok = sum(1 for s in sames if s.startswith("yes"))
        same_txt = f"{ok}/{len(sames)}"
        out.append(f"| {g} | {len(ks)} | {ratio_text(r1, 1)} | {ratio_text(rm, 1)} | {ratio_text(rn, 1)} | {same_txt} |")
    out.append("")
    if notes:
        out.append(notes.strip() + "\n")

    for g, ks in groups.items():
        out.append(f"## {g}\n")
        lk = g == "calcOpticalFlowPyrLK"
        hdr = "| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |"
        if lk:
            hdr = hdr + " µs/point 1T (OpenCV / cvlite) |"
        out.append(hdr)
        out.append("|---|---:|---:|---|---:|---:|---|---:|---|" + ("---|" if lk else ""))
        for k in ks:
            o1, l1, on1 = avg("1T", k, "ocv"), avg("1T", k, "lite"), avg("1T", k, "ocvn")
            om, lm = avg("MT", k, "ocv"), avg("MT", k, "lite")
            same = runs["1T"][0][k]["same"]
            note = runs["1T"][0][k]["note"]
            name = k[1].replace("|", "\\|") + (f" <sub>({note})</sub>" if note and not note.startswith("npts=") else "")
            row = (f"| {name} | {fmt(o1)} | {fmt(l1)} | {ratio_text(l1, o1)} | {fmt(om)} | {fmt(lm)} | "
                   f"{ratio_text(lm, om)} | {fmt(on1)} | {same} |")
            if lk:
                m = re.match(r"npts=(\d+)", note)
                if m:
                    n = int(m.group(1))
                    row += f" {o1 * 1000 / n:.2f} / {l1 * 1000 / n:.2f} |"
                else:
                    row += " - |"
            out.append(row)
        out.append("")

    out.append("## Run-to-run stability\n")
    if unstable:
        out.append("Measurements whose repetitions differ by more than 15% (all values in ms):\n")
        for mode, key, field, vals in unstable:
            who = "OpenCV" if field == "ocv" else "cvlite"
            out.append(f"- {mode} {key[0]} / {key[1]} [{who}]: " + ", ".join(fmt(v) for v in vals))
    else:
        out.append("All repeated measurements agree within 15%.")
    out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
