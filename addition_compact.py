# ============================================================================
# 精简版新增代码 - 直接添加到 python_sea_lion_sae_vis.ipynb Cell 6
# 依赖：前面的 FolderProfiler, load_models, plot_feature_landscape 已定义
# ============================================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from matplotlib.patches import FancyArrowPatch
import os

# ----------------------------------------------------------------------------
# Cell 6 (续): 计算所有组的统计信息（复用已有的 profiler）
# ----------------------------------------------------------------------------

print("\n" + "="*60)
print("Step 1: 收集所有组的统计信息...")
print("="*60)

all_stats = {}
datasets_config = [
    ("A_clean_python", "Python", "tab:orange"),
    ("B_attack_py2sl", "Attack Py→SL", "tab:red"),
    ("C_diff_py2sl", "Diff Py→SL", "gray"),
    ("D_clean_sealion", "Sea Lion", "tab:blue"),
    ("E_attack_sl2py", "Attack SL→Py", "tab:purple"),
    ("F_diff_sl2py", "Diff SL→Py", "gray"),
]

for folder, label, color in datasets_config:
    folder_path = os.path.join(DATASET_ROOT, folder)
    if os.path.exists(folder_path):
        stats = profiler.profile_folder(folder_path, label_override=label)
        all_stats[label] = stats
    else:
        print(f"⚠️ 未找到: {folder}")

print("\n✅ 所有组统计信息收集完成！")


# ----------------------------------------------------------------------------
# Cell 7: 定义综合对比图绘制函数
# ----------------------------------------------------------------------------

def get_top_shifted_features(clean_stats, attack_stats, top_k=12):
    """找出变化最大的特征"""
    clean_imp = clean_stats['mean'] * clean_stats['freq']
    attack_imp = attack_stats['mean'] * attack_stats['freq']
    shift = attack_imp - clean_imp
    
    enhanced_idx = np.where(shift > 0)[0]
    suppressed_idx = np.where(shift < 0)[0]
    
    top_enhanced = enhanced_idx[np.argsort(shift[enhanced_idx])[::-1][:top_k//2]]
    top_suppressed = suppressed_idx[np.argsort(shift[suppressed_idx])[:top_k//2]]
    
    return np.concatenate([top_enhanced, top_suppressed]), shift


def plot_attack_shift(clean_src, attack, clean_tgt, src_name, tgt_name,
                       src_color, attack_color, tgt_color):
    """
    绘制单次攻击的特征转移全景图（2x2布局）
    """
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)
    
    # --- 左上: Top-K特征对比 ---
    ax1 = fig.add_subplot(gs[0, 0])
    show_indices, shift = get_top_shifted_features(clean_src, attack, top_k=12)
    
    x = np.arange(len(show_indices))
    width = 0.35
    
    clean_vals = (clean_src['mean'] * clean_src['freq'])[show_indices]
    attack_vals = (attack['mean'] * attack['freq'])[show_indices]
    tgt_vals = (clean_tgt['mean'] * clean_tgt['freq'])[show_indices]
    
    ax1.bar(x - width, clean_vals, width, label=f'Clean {src_name}', color=src_color, alpha=0.8)
    ax1.bar(x, attack_vals, width, label=f'Attack', color=attack_color, alpha=0.8)
    ax1.bar(x + width, tgt_vals, width, label=f'Clean {tgt_name}', color=tgt_color, alpha=0.4)
    
    # 标注变化方向
    for i, idx in enumerate(show_indices):
        symbol = '↑' if shift[idx] > 0 else '↓'
        y_pos = max(attack_vals[i], tgt_vals[i]) + 0.01
        ax1.annotate(symbol, (x[i], y_pos), ha='center', fontsize=14, 
                    color='green' if shift[idx] > 0 else 'red', fontweight='bold')
    
    ax1.set_xlabel('Feature ID', fontsize=11)
    ax1.set_ylabel('Importance (Mean × Freq)', fontsize=11)
    ax1.set_title(f'Top Feature Changes', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(show_indices, rotation=45, fontsize=9)
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    
    # --- 右上: 特征空间PCA轨迹 ---
    ax2 = fig.add_subplot(gs[0, 1])
    
    # 采样特征用于可视化
    sample_idx = np.random.choice(len(clean_src['freq']), size=400, replace=False)
    
    clean_vec = np.column_stack([clean_src['mean'][sample_idx], clean_src['freq'][sample_idx]])
    attack_vec = np.column_stack([attack['mean'][sample_idx], attack['freq'][sample_idx]])
    tgt_vec = np.column_stack([clean_tgt['mean'][sample_idx], clean_tgt['freq'][sample_idx]])
    
    all_vecs = np.vstack([clean_vec, attack_vec, tgt_vec])
    pca = PCA(n_components=2)
    all_2d = pca.fit_transform(all_vecs)
    
    n = len(sample_idx)
    clean_2d = all_2d[:n]
    attack_2d = all_2d[n:2*n]
    tgt_2d = all_2d[2*n:]
    
    ax2.scatter(clean_2d[:, 0], clean_2d[:, 1], c=src_color, alpha=0.5, s=25, 
               label=f'Clean {src_name}', edgecolors='none')
    ax2.scatter(attack_2d[:, 0], attack_2d[:, 1], c=attack_color, alpha=0.6, s=25,
               label=f'Attack', edgecolors='none')
    ax2.scatter(tgt_2d[:, 0], tgt_2d[:, 1], c=tgt_color, alpha=0.3, s=25,
               label=f'Clean {tgt_name}', edgecolors='none')
    
    # 中心点和箭头
    c_center, a_center, t_center = clean_2d.mean(0), attack_2d.mean(0), tgt_2d.mean(0)
    
    for center, color in [(c_center, src_color), (a_center, attack_color), (t_center, tgt_color)]:
        ax2.scatter(*center, c=color, s=250, marker='*', edgecolors='black', linewidths=1.5, zorder=5)
    
    ax2.add_patch(FancyArrowPatch(c_center, a_center, arrowstyle='->', mutation_scale=20,
                                  linewidth=3, color='darkred', alpha=0.8))
    ax2.add_patch(FancyArrowPatch(a_center, t_center, arrowstyle='->', mutation_scale=15,
                                  linewidth=2, color='gray', linestyle='--', alpha=0.6))
    
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=11)
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=11)
    ax2.set_title('Feature Space Trajectory', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # --- 左下: 特征变化向量 ---
    ax3 = fig.add_subplot(gs[1, 0])
    
    top_change_idx = np.argsort(np.abs(shift))[::-1][:25]
    colors = ['green' if shift[i] > 0 else 'red' for i in top_change_idx]
    
    bars = ax3.barh(range(len(top_change_idx)), shift[top_change_idx], color=colors, alpha=0.7)
    ax3.set_yticks(range(len(top_change_idx)))
    ax3.set_yticklabels(top_change_idx, fontsize=8)
    ax3.set_xlabel('Importance Change', fontsize=11)
    ax3.set_title('Top Feature Shifts (Green=↑ Red=↓)', fontsize=13, fontweight='bold')
    ax3.axvline(x=0, color='black', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)
    
    # --- 右下: 统计摘要 ---
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    
    # 计算指标
    clean_imp = clean_src['mean'] * clean_src['freq']
    attack_imp = attack['mean'] * attack['freq']
    tgt_imp = clean_tgt['mean'] * clean_tgt['freq']
    
    l2_shift = np.linalg.norm(attack_imp - clean_imp)
    dist_to_tgt_clean = np.linalg.norm(clean_imp - tgt_imp)
    dist_to_tgt_attack = np.linalg.norm(attack_imp - tgt_imp)
    similarity_gain = np.corrcoef(attack['freq'], clean_tgt['freq'])[0,1] - \
                      np.corrcoef(clean_src['freq'], clean_tgt['freq'])[0,1]
    
    summary_text = f"""
    ┌─────────────────────────────────────┐
    │    Attack Statistics Summary        │
    ├─────────────────────────────────────┤
    │ Direction:      {src_name:>12} → {tgt_name:<12} │
    │                                     │
    │ Feature Shift:  {l2_shift:>8.4f} (L2 norm)   │
    │ Dist to Target: {dist_to_tgt_clean:>8.4f} → {dist_to_tgt_attack:<8.4f} │
    │ Similarity Δ:   {similarity_gain:>+8.4f}            │
    │                                     │
    │ Active Features:                    │
    │   Clean Source: {(clean_src['freq'] > 0.01).sum():>6}          │
    │   Attack:       {(attack['freq'] > 0.01).sum():>6}          │
    │   Clean Target: {(clean_tgt['freq'] > 0.01).sum():>6}          │
    └─────────────────────────────────────┘
    """
    ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.suptitle(f'{src_name} → {tgt_name} Attack: Comprehensive Analysis', 
                fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    
    return {
        'l2_shift': l2_shift,
        'dist_clean': dist_to_tgt_clean,
        'dist_attack': dist_to_tgt_attack,
        'similarity_gain': similarity_gain
    }


# ----------------------------------------------------------------------------
# Cell 8: 绘制 Python → Sea Lion 综合图
# ----------------------------------------------------------------------------

print("\n" + "="*60)
print("Step 2: 绘制 Python → Sea Lion 特征转移分析")
print("="*60)

metrics_py2sl = plot_attack_shift(
    clean_src=all_stats["Python"],
    attack=all_stats["Attack Py→SL"],
    clean_tgt=all_stats["Sea Lion"],
    src_name="Python",
    tgt_name="Sea Lion",
    src_color="tab:orange",
    attack_color="tab:red",
    tgt_color="tab:blue"
)


# ----------------------------------------------------------------------------
# Cell 9: 绘制 Sea Lion → Python 综合图
# ----------------------------------------------------------------------------

print("\n" + "="*60)
print("Step 3: 绘制 Sea Lion → Python 特征转移分析")
print("="*60)

metrics_sl2py = plot_attack_shift(
    clean_src=all_stats["Sea Lion"],
    attack=all_stats["Attack SL→Py"],
    clean_tgt=all_stats["Python"],
    src_name="Sea Lion",
    tgt_name="Python",
    src_color="tab:blue",
    attack_color="tab:purple",
    tgt_color="tab:orange"
)


# ----------------------------------------------------------------------------
# Cell 10 (可选): 双向对比摘要图
# ----------------------------------------------------------------------------

print("\n" + "="*60)
print("Step 4: 生成双向攻击对比摘要")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# 数据准备
py_clean, py_attack = all_stats["Python"], all_stats["Attack Py→SL"]
sl_clean, sl_attack = all_stats["Sea Lion"], all_stats["Attack SL→Py"]

py_imp = py_clean['mean'] * py_clean['freq']
py_att_imp = py_attack['mean'] * py_attack['freq']
sl_imp = sl_clean['mean'] * sl_clean['freq']
sl_att_imp = sl_attack['mean'] * sl_attack['freq']

# 1. 特征数量统计
ax = axes[0, 0]
categories = ['Active\nFeatures', 'Avg Freq', 'Avg Intensity']
py_values = [(py_clean['freq'] > 0.01).sum(), py_clean['freq'].mean(), py_clean['mean'].mean()]
py_attack_values = [(py_attack['freq'] > 0.01).sum(), py_attack['freq'].mean(), py_attack['mean'].mean()]
sl_values = [(sl_clean['freq'] > 0.01).sum(), sl_clean['freq'].mean(), sl_clean['mean'].mean()]
sl_attack_values = [(sl_attack['freq'] > 0.01).sum(), sl_attack['freq'].mean(), sl_attack['mean'].mean()]

x = np.arange(len(categories))
width = 0.2
ax.bar(x - 1.5*width, py_values, width, label='Py Clean', color='tab:orange', alpha=0.8)
ax.bar(x - 0.5*width, py_attack_values, width, label='Py Attack', color='tab:red', alpha=0.8)
ax.bar(x + 0.5*width, sl_values, width, label='SL Clean', color='tab:blue', alpha=0.8)
ax.bar(x + 1.5*width, sl_attack_values, width, label='SL Attack', color='tab:purple', alpha=0.8)
ax.set_ylabel('Value')
ax.set_title('Feature Statistics', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=9)
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.3)

# 2. Python Clean vs Attack
ax = axes[0, 1]
mask = (py_clean['freq'] > 0.01) | (py_attack['freq'] > 0.01)
ax.scatter(py_imp[mask], py_att_imp[mask], alpha=0.5, c='red', s=20, edgecolors='none')
max_val = max(py_imp.max(), py_att_imp.max())
ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='y=x')
ax.set_xlabel('Clean Python Importance')
ax.set_ylabel('Attacked Importance')
ax.set_title('Python: Clean vs Attack', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# 3. Sea Lion Clean vs Attack
ax = axes[0, 2]
mask = (sl_clean['freq'] > 0.01) | (sl_attack['freq'] > 0.01)
ax.scatter(sl_imp[mask], sl_att_imp[mask], alpha=0.5, c='purple', s=20, edgecolors='none')
max_val = max(sl_imp.max(), sl_att_imp.max())
ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='y=x')
ax.set_xlabel('Clean Sea Lion Importance')
ax.set_ylabel('Attacked Importance')
ax.set_title('Sea Lion: Clean vs Attack', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# 4. 目标相似度变化 (Python→SL)
ax = axes[1, 0]
sim_clean_py = np.corrcoef(py_clean['freq'], sl_clean['freq'])[0, 1]
sim_attack_py = np.corrcoef(py_attack['freq'], sl_clean['freq'])[0, 1]
ax.bar(['Clean vs\nTarget', 'Attack vs\nTarget'], 
       [sim_clean_py, sim_attack_py], 
       color=['tab:orange', 'tab:red'], alpha=0.7, edgecolor='black')
ax.set_ylabel('Correlation')
ax.set_title('Python→Sea Lion: Target Similarity', fontweight='bold')
ax.set_ylim(0, 1)
ax.grid(axis='y', alpha=0.3)
for i, v in enumerate([sim_clean_py, sim_attack_py]):
    ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

# 5. 目标相似度变化 (SL→Py)
ax = axes[1, 1]
sim_clean_sl = np.corrcoef(sl_clean['freq'], py_clean['freq'])[0, 1]
sim_attack_sl = np.corrcoef(sl_attack['freq'], py_clean['freq'])[0, 1]
ax.bar(['Clean vs\nTarget', 'Attack vs\nTarget'], 
       [sim_clean_sl, sim_attack_sl], 
       color=['tab:blue', 'tab:purple'], alpha=0.7, edgecolor='black')
ax.set_ylabel('Correlation')
ax.set_title('Sea Lion→Python: Target Similarity', fontweight='bold')
ax.set_ylim(0, 1)
ax.grid(axis='y', alpha=0.3)
for i, v in enumerate([sim_clean_sl, sim_attack_sl]):
    ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

# 6. 攻击强度对比
ax = axes[1, 2]
py_shift = np.linalg.norm(py_att_imp - py_imp)
sl_shift = np.linalg.norm(sl_att_imp - sl_imp)
py_to_sl_clean = np.linalg.norm(py_imp - sl_imp)
py_to_sl_attack = np.linalg.norm(py_att_imp - sl_imp)
sl_to_py_clean = np.linalg.norm(sl_imp - py_imp)
sl_to_py_attack = np.linalg.norm(sl_att_imp - py_imp)

categories = ['Shift\nMagnitude', 'Dist to Target\n(Clean)', 'Dist to Target\n(Attack)']
py_vals = [py_shift, py_to_sl_clean, py_to_sl_attack]
sl_vals = [sl_shift, sl_to_py_clean, sl_to_py_attack]

x = np.arange(len(categories))
width = 0.35
ax.bar(x - width/2, py_vals, width, label='Py→SL', color='tab:red', alpha=0.8)
ax.bar(x + width/2, sl_vals, width, label='SL→Py', color='tab:purple', alpha=0.8)
ax.set_ylabel('L2 Norm')
ax.set_title('Attack Magnitude Comparison', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=9)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.suptitle('Bidirectional Attack Analysis Summary', fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# 打印文字摘要
print("\n" + "="*60)
print("双向攻击分析摘要")
print("="*60)
print(f"\nPython → Sea Lion:")
print(f"  • 特征空间移动距离: {metrics_py2sl['l2_shift']:.4f}")
print(f"  • 与目标类距离: {metrics_py2sl['dist_clean']:.4f} → {metrics_py2sl['dist_attack']:.4f}")
print(f"  • 相似度提升: {metrics_py2sl['similarity_gain']:+.4f}")

print(f"\nSea Lion → Python:")
print(f"  • 特征空间移动距离: {metrics_sl2py['l2_shift']:.4f}")
print(f"  • 与目标类距离: {metrics_sl2py['dist_clean']:.4f} → {metrics_sl2py['dist_attack']:.4f}")
print(f"  • 相似度提升: {metrics_sl2py['similarity_gain']:+.4f}")

print("\n✅ 所有可视化完成！")
