"""Turn evaluate.py JSON reports (and train_log.jsonl files) into tables and figures.

    python report.py --reports runs/*/eval_best.json --logs runs/*/train_log.jsonl --out results

Writes results/summary.csv, results/*.csv and results/fig_*.png. In a notebook,
import the functions and call them directly to display the DataFrames.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Validated categorical order (fixed; a configuration keeps its color across figures).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NATIVE = "#666666"
TEXT, GRID = "#191919", "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TEXT, "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False, "font.size": 10,
})


def load_reports(paths):
    reports = []
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["_path"] = str(path)
        reports.append(data)
    return reports


def colors(reports):
    return {r["label"]: SERIES[i % len(SERIES)] for i, r in enumerate(reports)}


def _shared_quality_length(reports, dataset):
    """Longest evaluated length shared by all reports that include `dataset` (if any)."""
    sets = [
        {x["length"] for x in r.get("quality", []) if x["dataset"] == dataset}
        for r in reports
    ]
    sets = [s for s in sets if s]
    if not sets:
        return None
    common = set.intersection(*sets)
    return max(common) if common else None


def _pick_quality(r, dataset, target_length=None):
    q = [x for x in r.get("quality", []) if x["dataset"] == dataset]
    if not q:
        return None
    if target_length is not None:
        exact = [x for x in q if x["length"] == target_length]
        if exact:
            return exact[0]
    return max(q, key=lambda x: x["length"])


def summary_table(reports, quality_dataset="pg19", needle_context=None, quality_length=None):
    """One row per configuration: the headline numbers of DeepSeek-style evaluation.

    PPL/BPB/KL/Top-1 use positions beyond the local window at the longest shared
    `quality_dataset` length across `reports` (or `quality_length` when specified);
    Needle acc averages every task, depth and context (or only `needle_context`);
    decode uses the longest shared speed context (or longest available).
    """
    rows = []
    native_added = False
    shared_len = quality_length or _shared_quality_length(reports, quality_dataset)
    for r in reports:
        cfg = r.get("adapter_config") or {}
        kv = r.get("kv_summary") or {}
        q = _pick_quality(r, quality_dataset, shared_len)
        needle = pd.DataFrame(r.get("needle", []))
        speed = pd.DataFrame(r.get("speed", []))

        def needle_acc(method):
            if needle.empty:
                return None
            sel = needle[needle.method == method]
            if needle_context:
                sel = sel[sel.context == needle_context]
            return sel.accuracy.mean() if len(sel) else None

        def decode(method):
            if speed.empty or "decode_ms_per_token_median" not in speed:
                return None
            sel = speed[(speed.method == method)].dropna(subset=["decode_ms_per_token_median"])
            return sel.sort_values("context").decode_ms_per_token_median.iloc[-1] if len(sel) else None

        if q and not native_added:
            rows.append({
                "config": "Qwen3 gốc", "adapted_layers": 0, "m": None, "latent": None, "quant": "fp16", "fp8": None,
                "KV bytes/token": kv.get("native_bytes_per_token"), "KV ×nén": 1.0,
                "PPL": q["beyond_window"]["native_ppl"],
                "BPB": q["beyond_window"]["native_bpb"], "ΔBPB": 0.0,
                "KL(gốc‖CSA2)": 0.0, "Top-1 khớp": 1.0,
                "Needle acc": needle_acc("native"), "Decode ms/tok": decode("native"),
            })
            native_added = True
        modes = cfg.get("layer_modes", [])
        layer_m = cfg.get("layer_m")
        if modes and all(mode == "native" for mode in modes):
            m_disp = "native"
        elif layer_m:
            uniq = []
            for mode_i, m_i in zip(modes, layer_m):
                if mode_i == "full" and (not uniq or uniq[-1] != m_i):
                    uniq.append(m_i)
            m_disp = "→".join(map(str, uniq)) if len(uniq) > 1 else (uniq[0] if uniq else cfg.get("m"))
        else:
            m_disp = cfg.get("m")
        quant = cfg.get("kv_quant") or ("fp8" if cfg.get("kv_fp8") else "fp16")
        rows.append({
            "config": r["label"], "adapted_layers": len(modes), "m": m_disp,
            "latent": cfg.get("latent_dim") or "-", "quant": quant, "fp8": cfg.get("kv_fp8"),
            "KV bytes/token": kv.get("csa2_bytes_per_token"), "KV ×nén": kv.get("asymptotic_compression"),
            "PPL": q["beyond_window"]["csa2_ppl"] if q else None,
            "BPB": q["beyond_window"]["csa2_bpb"] if q else None,
            "ΔBPB": q["beyond_window"]["delta_bpb"] if q else None,
            "KL(gốc‖CSA2)": q["beyond_window"]["kl_native_to_csa2"] if q else None,
            "Top-1 khớp": q["beyond_window"]["top1_agreement"] if q else None,
            "Needle acc": needle_acc("csa2"), "Decode ms/tok": decode("csa2"),
        })
    return pd.DataFrame(rows)


def quality_table(reports):
    rows = []
    for r in reports:
        for q in r.get("quality", []):
            for region in ("all", "beyond_window"):
                if region in q:
                    rows.append({"config": r["label"], "dataset": q["dataset"], "length": q["length"],
                                 "region": region, **{k: v for k, v in q[region].items()}})
    return pd.DataFrame(rows)


def needle_table(reports):
    rows = []
    for r in reports:
        for n in r.get("needle", []):
            rows.append({"config": "Qwen3 gốc" if n["method"] == "native" else r["label"],
                         **{k: v for k, v in n.items() if k != "examples"}})
    return pd.DataFrame(rows).drop_duplicates(["config", "task", "context", "depth"]) if rows else pd.DataFrame()


def routing_table(reports):
    rows = [{"config": r["label"], **x} for r in reports for x in r.get("routing", [])]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def fig_kv(reports, out):
    """Measured cache memory vs context; native once, each configuration in its color."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    pal = colors(reports)
    native_drawn = False
    for r in reports:
        df = pd.DataFrame([x for x in r.get("kv", []) if not x.get("oom")])
        if df.empty:
            continue
        for method in ("native", "csa2"):
            sel = df[df.method == method].sort_values("context")
            if method == "native" and native_drawn:
                continue
            ax.plot(sel.context, sel.measured_cache_bytes / 2**20, marker="o",
                    color=NATIVE if method == "native" else pal[r["label"]],
                    linestyle="--" if method == "native" else "-",
                    label="Qwen3 gốc" if method == "native" else r["label"])
            native_drawn |= method == "native"
    ax.set(xlabel="Số token ngữ cảnh", ylabel="KV cache đo được (MiB)", title="Dung lượng KV cache theo độ dài")
    ax.set_xscale("log", base=2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_kv_memory.png")
    return fig


def fig_kv_breakdown(reports, out, context=None):
    """Stacked components of the analytic cache at one context (the three compression factors)."""
    names, parts = [], []
    if context is None:
        context = max((x["context"] for r in reports for x in r.get("kv", []) if "analytic" in x), default=0)
    for r in reports:
        rows = [x for x in r.get("kv", []) if x.get("method") == "csa2" and x.get("context") == context]
        if rows:
            names.append(r["label"])
            parts.append(rows[0]["analytic"])
            native = rows[0]["analytic"]["native_reference"]
    if not names:
        return None
    keys = [("native_dense", "Tầng dense giữ nguyên"), ("local_windows", "Cửa sổ cục bộ"),
            ("global_main", "Global KV (main)"), ("global_indexer_k", "Indexer K")]
    fig, ax = plt.subplots(figsize=(6.4, 0.6 * len(names) + 1.8))
    names_all = ["Qwen3 gốc"] + names
    left = [0.0] * len(names_all)
    for i, (key, title) in enumerate(keys):
        vals = [native / 2**20 if key == "native_dense" else 0.0] + [p[key] / 2**20 for p in parts]
        ax.barh(names_all, vals, left=left, color=SERIES[i], label=title, edgecolor="white", linewidth=2)
        left = [a + b for a, b in zip(left, vals)]
    for y, total in enumerate(left):
        ax.text(total, y, f" {total:.0f} MiB", va="center", color=TEXT, fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="MiB", title=f"Thành phần KV cache tại {context} token (giải tích)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_kv_breakdown.png")
    return fig


def fig_position_loss(reports, out, dataset="pg19", quality_length=None):
    """Loss vs token position (long-context use of the cache)."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    pal = colors(reports)
    native_drawn = False
    shared_len = quality_length or _shared_quality_length(reports, dataset)
    for r in reports:
        entry = _pick_quality(r, dataset, shared_len)
        if not entry:
            continue
        curve = pd.DataFrame(entry["by_position"])
        if not native_drawn:
            ax.plot(curve.position_end, curve.native_nll, color=NATIVE, linestyle="--", label="Qwen3 gốc")
            native_drawn = True
        ax.plot(curve.position_end, curve.csa2_nll, color=pal[r["label"]], label=r["label"])
    ax.set(xlabel="Vị trí token", ylabel="NLL trung bình (nats)", title=f"Loss theo vị trí ({dataset})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"fig_loss_by_position_{dataset}.png")
    return fig


def fig_pareto(reports, out, dataset="pg19", quality_length=None):
    """KV compression vs quality loss: the trade-off the paper is about."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    pal = colors(reports)
    ax.scatter([1], [0], s=64, color=NATIVE, zorder=3)
    ax.annotate("Qwen3 gốc", (1, 0), textcoords="offset points", xytext=(6, 6), color=TEXT, fontsize=9)
    shared_len = quality_length or _shared_quality_length(reports, dataset)
    for r in reports:
        entry = _pick_quality(r, dataset, shared_len)
        kv = r.get("kv_summary")
        if not entry or not kv:
            continue
        d = entry["beyond_window"]["delta_bpb"]
        x = kv["asymptotic_compression"]
        ax.scatter([x], [d], s=64, color=pal[r["label"]], zorder=3, edgecolor="white", linewidth=2)
        ax.annotate(r["label"], (x, d), textcoords="offset points", xytext=(6, 6), color=TEXT, fontsize=9)
    ax.set(xlabel="Hệ số nén KV (lần, càng lớn càng tốt)", ylabel="ΔBPB so với gốc (càng nhỏ càng tốt)",
           title="Đánh đổi nén KV – chất lượng")
    ax.set_xscale("log", base=2)
    fig.tight_layout()
    fig.savefig(out / f"fig_pareto_{dataset}.png")
    return fig


def fig_needle(reports, out, task="passkey"):
    """Accuracy heatmaps (depth x context), sequential single hue."""
    table = needle_table(reports)
    if table.empty:
        return None
    table = table[table.task == task]
    configs = list(dict.fromkeys(table.config))
    fig, axes = plt.subplots(1, len(configs), figsize=(3.2 * len(configs), 3), squeeze=False)
    for ax, config in zip(axes[0], configs):
        grid = table[table.config == config].pivot(index="depth", columns="context", values="accuracy")
        im = ax.imshow(grid.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(grid.columns)), grid.columns)
        ax.set_yticks(range(len(grid.index)), [f"{d:g}%" for d in grid.index])
        for (i, j), v in pd.DataFrame(grid.values).stack().items():
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else TEXT)
        ax.set(title=config, xlabel="Ngữ cảnh (token)")
        ax.grid(False)
    axes[0][0].set_ylabel("Độ sâu needle")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Accuracy")
    fig.suptitle(f"Truy xuất ngữ cảnh dài: {task}")
    fig.savefig(out / f"fig_needle_{task}.png", bbox_inches="tight")
    return fig


def fig_speed(reports, out):
    """Decode latency vs context (one measure per chart: no dual axis)."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    pal = colors(reports)
    native_drawn = False
    for r in reports:
        df = pd.DataFrame([x for x in r.get("speed", []) if not x.get("oom")])
        if df.empty:
            continue
        for method in ("native", "csa2"):
            if method == "native" and native_drawn:
                continue
            sel = df[df.method == method].sort_values("context")
            ax.plot(sel.context, sel.decode_ms_per_token_median, marker="o",
                    color=NATIVE if method == "native" else pal[r["label"]],
                    linestyle="--" if method == "native" else "-",
                    label="Qwen3 gốc" if method == "native" else r["label"])
            native_drawn |= method == "native"
    ax.set(xlabel="Số token ngữ cảnh", ylabel="Decode (ms/token, median)", title="Tốc độ decode")
    ax.set_xscale("log", base=2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_decode_latency.png")
    return fig


def fig_routing(reports, out):
    """Per-layer share of teacher attention mass captured by the selected Top-K."""
    table = routing_table(reports)
    if table.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    pal = colors(reports)
    for config, sel in table.groupby("config", sort=False):
        ax.plot(sel.layer, sel.teacher_selected_mass_fraction, marker="o", color=pal[config], label=config)
        ax.plot(sel.layer, sel.read_fraction_of_entries, color=pal[config], linestyle=":", linewidth=1.5)
    ax.set(xlabel="Tầng (Full / Reindex)", ylabel="Tỉ lệ",
           title="Khối lượng attention teacher giữ được bởi Top-K (nét liền)\nso với tỉ lệ mục được đọc (nét chấm)")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_routing.png")
    return fig


def fig_training(log_paths, out):
    """Training CE and validation CE per run (two separate panels, shared x)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, path in enumerate(log_paths):
        name = Path(path).parent.name
        df = pd.read_json(path, lines=True)
        color = SERIES[i % len(SERIES)]
        if "ce" in df:
            tr = df.dropna(subset=["ce"])
            axes[0].plot(tr.step, tr.ce.rolling(5, min_periods=1).mean(), color=color, label=name)
        if "validation_ce" in df:
            va = df.dropna(subset=["validation_ce"])
            axes[1].plot(va.step, va.validation_ce, marker="o", color=color, label=name)
    axes[0].set(xlabel="Bước", ylabel="CE huấn luyện (trung bình trượt 5)", title="Loss huấn luyện")
    axes[1].set(xlabel="Bước", ylabel="CE validation", title="Loss validation")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_training.png")
    return fig


def build_all(report_paths, log_paths, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reports = load_reports(report_paths)
    tables = {"summary": summary_table(reports), "quality": quality_table(reports),
              "needle": needle_table(reports), "routing": routing_table(reports)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    figures = [fig_kv(reports, out), fig_kv_breakdown(reports, out), fig_pareto(reports, out),
               fig_position_loss(reports, out), fig_needle(reports, out, "passkey"),
               fig_needle(reports, out, "multikey"), fig_speed(reports, out), fig_routing(reports, out)]
    if log_paths:
        figures.append(fig_training(log_paths, out))
    return tables, [f for f in figures if f is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--logs", nargs="*", default=[])
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    import sys
    plt.switch_backend("Agg")  # script mode: files only; notebooks keep their inline backend
    sys.stdout.reconfigure(encoding="utf-8")
    tables, _ = build_all(args.reports, args.logs, args.out)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(tables["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
