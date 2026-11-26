"""
generate_charts.py — Sinh 7 biểu đồ từ kết quả thí nghiệm.

Chạy: python src/generate_charts.py
Output: results/plots/chart{1..7}_*.png
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless
import matplotlib.pyplot as plt
import numpy as np

# ── Paths ──
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')
PLOTS = os.path.join(RESULTS, 'plots')
os.makedirs(PLOTS, exist_ok=True)

# ── Load data ──
df_base = pd.read_csv(os.path.join(RESULTS, 'baseline.csv'))
df_exp  = pd.read_csv(os.path.join(RESULTS, 'experiments.csv'))
df_pk_base = pd.read_csv(os.path.join(RESULTS, 'passkey_baseline.csv'))
try:
    df_pk_exp = pd.read_csv(os.path.join(RESULTS, 'passkey_experiments.csv'))
except FileNotFoundError:
    df_pk_exp = pd.DataFrame()

# Combine
df_all = pd.concat([df_base.assign(config='baseline'), df_exp], ignore_index=True)
print(f"Loaded {len(df_all)} rows, configs: {sorted(df_all['config'].unique())}")

# ── Color palette ──
colors = {
    'baseline':             '#F44336',
    'window_only':          '#9E9E9E',
    'topk_m1_K128':         '#E91E63',
    'csa2_m2_K64':          '#64B5F6',
    'csa2_m2_K128':         '#2196F3',
    'csa2_m2_K256':         '#1565C0',
    'csa2_m2_K128_rand':    '#FF9800',
    'csa2_m2_K128_recency': '#9C27B0',
    'csa2_m4_K128':         '#00BCD4',
    'xlayer_4full':         '#4CAF50',
    'xlayer_7full':         '#8BC34A',
    'xlayer_reindex':       '#009688',
}

plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 11


# ════════════════════════════════════════════════════════════════
# CHART 1: PPL vs KV Memory (scatter, N=2048)
# ════════════════════════════════════════════════════════════════
def chart1():
    fig, ax = plt.subplots(figsize=(12, 7))
    N_target = 2048
    df2 = df_all[df_all['N'] == N_target].copy()

    for _, row in df2.iterrows():
        cfg = row['config']
        mem = row.get('kv_memory_mib', 224)
        ppl = row['ppl']
        ax.scatter(mem, ppl, s=140, c=colors.get(cfg, '#607D8B'),
                   zorder=5, edgecolors='white', linewidth=1.5)
        ax.annotate(cfg, (mem, ppl),
                    textcoords='offset points', xytext=(8, 5), fontsize=8)

    ax.set_xlabel('KV Cache Memory (MiB)', fontsize=13)
    ax.set_ylabel('Perplexity (PPL)', fontsize=13)
    ax.set_title(f'PPL vs KV Memory — N={N_target}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.annotate('↓ Thấp hơn = Tốt hơn\n← Ít bộ nhớ hơn',
                xy=(0.95, 0.95), xycoords='axes fraction',
                fontsize=10, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    plt.tight_layout()
    out = os.path.join(PLOTS, 'chart1_ppl_vs_memory.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {out}")


# ════════════════════════════════════════════════════════════════
# CHART 2: Decode Latency vs N
# ════════════════════════════════════════════════════════════════
def chart2():
    fig, ax = plt.subplots(figsize=(10, 6))
    lat_cfgs = ['baseline', 'topk_m1_K128', 'csa2_m2_K128', 'window_only', 'xlayer_reindex']
    for cfg in lat_cfgs:
        subset = df_all[df_all['config'] == cfg]
        if 'decode_mean_ms_per_token' in subset.columns and len(subset) > 0:
            ax.errorbar(subset['N'], subset['decode_mean_ms_per_token'],
                        yerr=subset.get('decode_std_ms_per_token', 0),
                        fmt='o-', label=cfg, capsize=4, markersize=8,
                        color=colors.get(cfg, '#607D8B'))
    ax.set_xlabel('Context Length (N)', fontsize=13)
    ax.set_ylabel('Decode Latency (ms/token)', fontsize=13)
    ax.set_title('Decode Latency vs Context Length', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(PLOTS, 'chart2_latency.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {out}")


# ════════════════════════════════════════════════════════════════
# CHART 3: Passkey Heatmap (Baseline vs CSA2)
# ════════════════════════════════════════════════════════════════
def chart3():
    depths = [10, 30, 50, 70, 90]
    Ns = [1024, 2048, 4096]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Baseline
    heat_base = np.zeros((len(depths), len(Ns)))
    for i, d in enumerate(depths):
        for j, n in enumerate(Ns):
            row = df_pk_base[(df_pk_base['depth_percent'] == d) & (df_pk_base['N'] == n)]
            if len(row) > 0:
                heat_base[i, j] = row['passkey_accuracy'].values[0]

    im1 = axes[0].imshow(heat_base, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    axes[0].set_xticks(range(len(Ns))); axes[0].set_xticklabels([str(n) for n in Ns])
    axes[0].set_yticks(range(len(depths))); axes[0].set_yticklabels([f'{d}%' for d in depths])
    axes[0].set_xlabel('Context Length (N)')
    axes[0].set_ylabel('Passkey Depth')
    axes[0].set_title('Passkey Accuracy — Baseline')
    for i in range(len(depths)):
        for j in range(len(Ns)):
            axes[0].text(j, i, f'{heat_base[i,j]:.0%}', ha='center', va='center', fontsize=12)

    # CSA2 m2 K128
    if not df_pk_exp.empty:
        heat_csa2 = np.zeros((len(depths), len(Ns)))
        df_pk_csa2 = df_pk_exp[df_pk_exp['config'] == 'csa2_m2_K128']
        for i, d in enumerate(depths):
            for j, n in enumerate(Ns):
                row = df_pk_csa2[(df_pk_csa2['depth_percent'] == d) & (df_pk_csa2['N'] == n)]
                if len(row) > 0:
                    heat_csa2[i, j] = row['passkey_accuracy'].values[0]
        im2 = axes[1].imshow(heat_csa2, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
        axes[1].set_xticks(range(len(Ns))); axes[1].set_xticklabels([str(n) for n in Ns])
        axes[1].set_yticks(range(len(depths))); axes[1].set_yticklabels([f'{d}%' for d in depths])
        axes[1].set_xlabel('Context Length (N)')
        axes[1].set_title('Passkey Accuracy — CSA2 (m=2, K=128)')
        for i in range(len(depths)):
            for j in range(len(Ns)):
                axes[1].text(j, i, f'{heat_csa2[i,j]:.0%}', ha='center', va='center', fontsize=12)

    plt.colorbar(im2 if not df_pk_exp.empty else im1, ax=axes, label='Accuracy')
    plt.tight_layout()
    out = os.path.join(PLOTS, 'chart3_passkey_heatmap.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {out}")


# ════════════════════════════════════════════════════════════════
# CHART 4: Scorer Comparison (bar, N=2048)
# ════════════════════════════════════════════════════════════════
def chart4():
    scorer_cfgs = ['csa2_m2_K128', 'csa2_m2_K128_rand', 'csa2_m2_K128_recency']
    df_sc = df_all[(df_all['config'].isin(scorer_cfgs)) & (df_all['N'] == 2048)]

    if len(df_sc) == 0:
        print("  ✗ chart4: no data for scorer configs at N=2048")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    bar_colors = ['#2196F3', '#FF9800', '#9C27B0']
    labels = ['relu_sum', 'random', 'recency']

    ppls = df_sc.sort_values('config', key=lambda s: s.map({
        'csa2_m2_K128': 0, 'csa2_m2_K128_rand': 1, 'csa2_m2_K128_recency': 2
    }))

    # PPL
    axes[0].bar(labels, ppls['ppl'].values, color=bar_colors)
    axes[0].set_ylabel('Perplexity (PPL)')
    axes[0].set_title('PPL by Scorer (N=2048)', fontweight='bold')
    for i, v in enumerate(ppls['ppl'].values):
        axes[0].text(i, v + 20, f'{v:.0f}', ha='center', fontsize=10)

    # Top-1 Agreement
    if 'top1_agreement' in ppls.columns:
        axes[1].bar(labels, ppls['top1_agreement'].values, color=bar_colors)
        axes[1].set_ylabel('Top-1 Agreement')
        axes[1].set_title('Fidelity by Scorer (N=2048)', fontweight='bold')
        axes[1].set_ylim(0, 1)
        for i, v in enumerate(ppls['top1_agreement'].values):
            axes[1].text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=10)

    # KL Divergence
    if 'kl_divergence' in ppls.columns:
        axes[2].bar(labels, ppls['kl_divergence'].values, color=bar_colors)
        axes[2].set_ylabel('KL Divergence')
        axes[2].set_title('KL Divergence by Scorer (N=2048)', fontweight='bold')
        for i, v in enumerate(ppls['kl_divergence'].values):
            axes[2].text(i, v + 0.1, f'{v:.2f}', ha='center', fontsize=10)

    plt.tight_layout()
    out = os.path.join(PLOTS, 'chart4_scorer_comparison.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {out}")


# ════════════════════════════════════════════════════════════════
# CHART 5: Cross-Layer Ablation
# ════════════════════════════════════════════════════════════════
def chart5():
    xl_cfgs = ['baseline', 'csa2_m2_K128', 'xlayer_4full', 'xlayer_7full', 'xlayer_reindex']
    df_xl = df_all[df_all['config'].isin(xl_cfgs)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for cfg in xl_cfgs:
        subset = df_xl[df_xl['config'] == cfg]
        c = colors.get(cfg, '#607D8B')
        axes[0].plot(subset['N'], subset['ppl'], 'o-', label=cfg, markersize=8, color=c)
        if 'kv_memory_mib' in subset.columns:
            axes[1].plot(subset['N'], subset['kv_memory_mib'], 'o-', label=cfg, markersize=8, color=c)

    axes[0].set_xlabel('Context Length (N)')
    axes[0].set_ylabel('Perplexity (PPL)')
    axes[0].set_title('PPL — Cross-Layer Ablation', fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Context Length (N)')
    axes[1].set_ylabel('KV Memory (MiB)')
    axes[1].set_title('Memory — Cross-Layer Ablation', fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(PLOTS, 'chart5_cross_layer.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {out}")


# ════════════════════════════════════════════════════════════════
# CHART 6: Memory Breakdown (pie + bar)
# ════════════════════════════════════════════════════════════════
def chart6():
    from kv_memory import qwen3_csa2_memory, qwen3_baseline_memory

    N = 2048
    mem = qwen3_csa2_memory(N, m=2, K=128, n_win=128,
                             n_swa_layers=2, n_full_layers=4,
                             n_reindex_layers=2, n_reuse_layers=20)
    bd = mem['breakdown']
    labels_pie = ['SWA layers', 'Full layers', 'Reindex layers', 'Reuse layers']
    sizes = [bd['swa_bytes'], bd['full_bytes'], bd['reindex_bytes'], bd['reuse_bytes']]
    colors_pie = ['#FF9800', '#F44336', '#2196F3', '#4CAF50']
    explode = (0, 0.05, 0, 0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].pie(sizes, explode=explode, labels=labels_pie, colors=colors_pie,
                autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11})
    axes[0].set_title(f'KV Memory Breakdown — CSA2 + Cross-Layer (N={N})', fontsize=13, fontweight='bold')

    base_mem = qwen3_baseline_memory(N)
    csa2_all_full = qwen3_csa2_memory(N, m=2, K=128, n_win=128,
                                       n_swa_layers=0, n_full_layers=28)

    bar_data = {
        'Baseline': base_mem['mib'],
        'CSA2\n(all Full)': csa2_all_full['mib'],
        'CSA2\n+Cross-Layer': mem['mib'],
    }
    bars = axes[1].bar(bar_data.keys(), bar_data.values(),
                       color=['#F44336', '#2196F3', '#4CAF50'])
    axes[1].set_ylabel('KV Memory (MiB)')
    axes[1].set_title(f'Memory Comparison (N={N})', fontweight='bold')
    for i, (k, v) in enumerate(bar_data.items()):
        axes[1].text(i, v + 2, f'{v:.0f}', ha='center', fontsize=11)

    plt.tight_layout()
    out = os.path.join(PLOTS, 'chart6_memory_breakdown.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {out}")


# ════════════════════════════════════════════════════════════════
# CHART 7: Summary Table (N=2048)
# ════════════════════════════════════════════════════════════════
def chart7():
    df_summary = df_all[df_all['N'] == 2048].copy()
    summary_cols = ['config', 'ppl', 'bpb', 'top1_agreement', 'kl_divergence',
                    'kv_memory_mib', 'savings_percent',
                    'decode_mean_ms_per_token']
    existing_cols = [c for c in summary_cols if c in df_summary.columns]
    df_display = df_summary[existing_cols].sort_values('ppl')

    # Nicer column labels
    col_rename = {
        'config': 'Config',
        'ppl': 'PPL',
        'bpb': 'BPB',
        'top1_agreement': 'Top-1',
        'kl_divergence': 'KL Div',
        'kv_memory_mib': 'KV MiB',
        'savings_percent': 'Savings %',
        'decode_mean_ms_per_token': 'Dec ms/tok',
    }
    display_cols = [col_rename.get(c, c) for c in existing_cols]

    fig, ax = plt.subplots(figsize=(16, len(df_display) * 0.6 + 2))
    ax.axis('off')

    cell_text = df_display.round(4).values.tolist()
    table = ax.table(
        cellText=cell_text,
        colLabels=display_cols,
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)

    # Color header
    for j in range(len(display_cols)):
        table[0, j].set_facecolor('#2196F3')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Highlight baseline row
    for i, row_vals in enumerate(cell_text, start=1):
        if row_vals[0] == 'baseline':
            for j in range(len(display_cols)):
                table[i, j].set_facecolor('#FFEBEE')
        elif 'topk' in str(row_vals[0]):
            for j in range(len(display_cols)):
                table[i, j].set_facecolor('#E8F5E9')

    ax.set_title('Summary of All Configurations (N=2048)',
                 fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    out = os.path.join(PLOTS, 'chart7_summary_table.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {out}")


# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("Generating charts...")
    chart1()
    chart2()
    chart3()
    chart4()
    chart5()
    chart6()
    chart7()
    print(f"\n✅ All 7 charts saved to {PLOTS}")

