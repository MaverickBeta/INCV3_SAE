# ============================================================================
# 在 python_sea_lion_sae_vis.ipynb 末尾继续添加的代码
# 用于绘制 Python↔Sea Lion 双向特征转移的综合对比图
# ============================================================================

"""
在之前的 cell 之后继续添加以下代码单元
"""

# %% Cell: 定义对比分析函数
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

def compute_feature_shift(clean_stats, attack_stats):
    """
    计算特征从 Clean 到 Attack 的变化向量
    返回: shift_vector, shift_magnitude, shift_direction
    """
    clean_mean = clean_stats['mean'] * clean_stats['freq']  # 加权特征
    attack_mean = attack_stats['mean'] * attack_stats['freq']
    
    shift = attack_mean - clean_mean
    magnitude = np.abs(shift)
    direction = np.sign(shift)
    
    return shift, magnitude, direction

def get_top_shifted_features(clean_stats, attack_stats, target_stats=None, top_k=15):
    """
    找出变化最大的特征
    
    分类:
    - 增强特征: Attack > Clean (向目标类靠近)
    - 抑制特征: Attack < Clean (远离源类)
    - 噪声特征: Diff 中激活强烈但 Attack/Clean 中不活跃
    """
    clean_imp = clean_stats['mean'] * clean_stats['freq']
    attack_imp = attack_stats['mean'] * attack_stats['freq']
    diff_imp = target_stats['mean'] * target_stats['freq'] if target_stats else np.zeros_like(clean_imp)
    
    shift = attack_imp - clean_imp
    
    # 分类特征
    enhanced_idx = np.where(shift > 0)[0]  # 攻击增强的特征
    suppressed_idx = np.where(shift < 0)[0]  # 攻击抑制的特征
    
    # 按变化幅度排序
    top_enhanced = enhanced_idx[np.argsort(shift[enhanced_idx])[::-1][:top_k]]
    top_suppressed = suppressed_idx[np.argsort(shift[suppressed_idx])[:top_k]]
    
    return {
        'enhanced': top_enhanced,
        'suppressed': top_suppressed,
        'shift_values': shift
    }


# %% Cell: 绘制综合对比图函数

def plot_comprehensive_shift(clean_src_stats, attack_stats, diff_stats, 
                              clean_tgt_stats, 
                              src_name, tgt_name,
                              src_color, attack_color, diff_color, tgt_color,
                              figsize=(20, 10)):
    """
    绘制综合特征转移图
    
    布局:
    - 左侧: Top-K特征变化对比 (3组柱状图)
    - 右侧上: 特征重要性散点 (展示Clean→Attack的移动)
    - 右侧下: 特征变化向量 (Top变化特征)
    """
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.3, wspace=0.3)
    
    # ========== 左图: Top-K特征对比 ==========
    ax1 = fig.add_subplot(gs[:, 0])
    
    shift_analysis = get_top_shifted_features(clean_src_stats, attack_stats, diff_stats, top_k=12)
    
    # 选取Top增强和Top抑制特征展示
    show_indices = np.concatenate([
        shift_analysis['enhanced'][:6],
        shift_analysis['suppressed'][:6]
    ])
    
    x = np.arange(len(show_indices))
    width = 0.25
    
    clean_vals = clean_src_stats['mean'][show_indices] * clean_src_stats['freq'][show_indices]
    attack_vals = attack_stats['mean'][show_indices] * attack_stats['freq'][show_indices]
    diff_vals = diff_stats['mean'][show_indices] * diff_stats['freq'][show_indices]
    tgt_vals = clean_tgt_stats['mean'][show_indices] * clean_tgt_stats['freq'][show_indices]
    
    bars1 = ax1.bar(x - 1.5*width, clean_vals, width, label=f'Clean {src_name}', color=src_color, alpha=0.8)
    bars2 = ax1.bar(x - 0.5*width, attack_vals, width, label=f'Attack ({src_name}→{tgt_name})', color=attack_color, alpha=0.8)
    bars3 = ax1.bar(x + 0.5*width, diff_vals, width, label='Diff Noise', color=diff_color, alpha=0.6)
    bars4 = ax1.bar(x + 1.5*width, tgt_vals, width, label=f'Clean {tgt_name}', color=tgt_color, alpha=0.4)
    
    # 标注增强/抑制
    for i, idx in enumerate(show_indices):
        if idx in shift_analysis['enhanced']:
            ax1.annotate('↑', (x[i], max(attack_vals[i], tgt_vals[i]) + 0.01), 
                        ha='center', fontsize=14, color='green', fontweight='bold')
        else:
            ax1.annotate('↓', (x[i], max(attack_vals[i], clean_vals[i]) + 0.01), 
                        ha='center', fontsize=14, color='red', fontweight='bold')
    
    ax1.set_xlabel('Feature ID', fontsize=12)
    ax1.set_ylabel('Importance (Mean × Freq)', fontsize=12)
    ax1.set_title(f'Top Feature Changes: {src_name} → {tgt_name}', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(show_indices, rotation=45)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    
    # ========== 右上: 特征空间分布 (PCA投影) ==========
    ax2 = fig.add_subplot(gs[0, 1])
    
    # 构建特征向量用于降维 (采样部分特征避免过于密集)
    sample_idx = np.random.choice(len(clean_src_stats['freq']), size=500, replace=False)
    
    clean_vec = np.column_stack([
        clean_src_stats['mean'][sample_idx],
        clean_src_stats['freq'][sample_idx]
    ])
    attack_vec = np.column_stack([
        attack_stats['mean'][sample_idx],
        attack_stats['freq'][sample_idx]
    ])
    tgt_vec = np.column_stack([
        clean_tgt_stats['mean'][sample_idx],
        clean_tgt_stats['freq'][sample_idx]
    ])
    
    # 合并并PCA
    all_vecs = np.vstack([clean_vec, attack_vec, tgt_vec])
    pca = PCA(n_components=2)
    all_2d = pca.fit_transform(all_vecs)
    
    n = len(sample_idx)
    clean_2d = all_2d[:n]
    attack_2d = all_2d[n:2*n]
    tgt_2d = all_2d[2*n:]
    
    # 绘制散点
    ax2.scatter(clean_2d[:, 0], clean_2d[:, 1], c=src_color, alpha=0.5, s=30, 
               label=f'Clean {src_name}', edgecolors='none')
    ax2.scatter(attack_2d[:, 0], attack_2d[:, 1], c=attack_color, alpha=0.6, s=30,
               label=f'Attack', edgecolors='none')
    ax2.scatter(tgt_2d[:, 0], tgt_2d[:, 1], c=tgt_color, alpha=0.3, s=30,
               label=f'Clean {tgt_name}', edgecolors='none')
    
    # 绘制中心点和转移箭头
    clean_center = clean_2d.mean(axis=0)
    attack_center = attack_2d.mean(axis=0)
    tgt_center = tgt_2d.mean(axis=0)
    
    ax2.scatter(*clean_center, c=src_color, s=200, marker='*', edgecolors='black', linewidths=2, zorder=5)
    ax2.scatter(*attack_center, c=attack_color, s=200, marker='*', edgecolors='black', linewidths=2, zorder=5)
    ax2.scatter(*tgt_center, c=tgt_color, s=200, marker='*', edgecolors='black', linewidths=2, zorder=5)
    
    # 绘制转移箭头
    arrow1 = FancyArrowPatch(clean_center, attack_center, 
                            arrowstyle='->', mutation_scale=20, 
                            linewidth=3, color='darkred', alpha=0.8)
    arrow2 = FancyArrowPatch(attack_center, tgt_center,
                            arrowstyle='->', mutation_scale=15,
                            linewidth=2, color='gray', linestyle='--', alpha=0.6)
    ax2.add_patch(arrow1)
    ax2.add_patch(arrow2)
    
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)', fontsize=11)
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)', fontsize=11)
    ax2.set_title(f'Feature Space Trajectory (PCA)', fontsize=13, fontweight='bold')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # ========== 右下: 特征变化直方图 ==========
    ax3 = fig.add_subplot(gs[1, 1])
    
    shift = shift_analysis['shift_values']
    
    # 选择Top 30变化最大的特征
    top_change_idx = np.argsort(np.abs(shift))[::-1][:30]
    
    colors = ['green' if shift[i] > 0 else 'red' for i in top_change_idx]
    
    bars = ax3.barh(range(len(top_change_idx)), shift[top_change_idx], color=colors, alpha=0.7)
    ax3.set_yticks(range(len(top_change_idx)))
    ax3.set_yticklabels(top_change_idx, fontsize=9)
    ax3.set_xlabel('Importance Change (Attack - Clean)', fontsize=11)
    ax3.set_title(f'Top Feature Shifts (Green=Enhanced, Red=Suppressed)', fontsize=13, fontweight='bold')
    ax3.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)
    
    # 添加数值标注
    for i, (idx, bar) in enumerate(zip(top_change_idx, bars)):
        width = bar.get_width()
        ax3.annotate(f'{width:.2f}',
                    xy=(width, bar.get_y() + bar.get_height()/2),
                    xytext=(3 if width > 0 else -3, 0),
                    textcoords='offset points',
                    ha='left' if width > 0 else 'right',
                    va='center', fontsize=8)
    
    plt.suptitle(f'{src_name} → {tgt_name} Attack: Feature Space Analysis', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    
    return shift_analysis


# %% Cell: 计算所有组的统计信息

# 首先收集所有组的统计数据 (假设前面的cell已经运行过)
print("\n" + "="*60)
print("正在收集所有组的统计信息用于对比分析...")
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
        print(f"✅ 已收集: {label}")
    else:
        print(f"❌ 未找到: {folder}")


# %% Cell: 绘制 Python → Sea Lion 综合图

print("\n" + "="*60)
print("绘制: Python → Sea Lion 特征转移分析")
print("="*60)

if all_stats.get("Python") and all_stats.get("Attack Py→SL") and all_stats.get("Sea Lion"):
    shift_py2sl = plot_comprehensive_shift(
        clean_src_stats=all_stats["Python"],
        attack_stats=all_stats["Attack Py→SL"],
        diff_stats=all_stats.get("Diff Py→SL", all_stats["Attack Py→SL"]),  # 如果没有diff用attack代替
        clean_tgt_stats=all_stats["Sea Lion"],
        src_name="Python",
        tgt_name="Sea Lion",
        src_color="tab:orange",
        attack_color="tab:red",
        diff_color="gray",
        tgt_color="tab:blue",
        figsize=(20, 12)
    )
else:
    print("缺少必要的数据，跳过绘图")


# %% Cell: 绘制 Sea Lion → Python 综合图

print("\n" + "="*60)
print("绘制: Sea Lion → Python 特征转移分析")
print("="*60)

if all_stats.get("Sea Lion") and all_stats.get("Attack SL→Py") and all_stats.get("Python"):
    shift_sl2py = plot_comprehensive_shift(
        clean_src_stats=all_stats["Sea Lion"],
        attack_stats=all_stats["Attack SL→Py"],
        diff_stats=all_stats.get("Diff SL→Py", all_stats["Attack SL→Py"]),
        clean_tgt_stats=all_stats["Python"],
        src_name="Sea Lion",
        tgt_name="Python",
        src_color="tab:blue",
        attack_color="tab:purple",
        diff_color="gray",
        tgt_color="tab:orange",
        figsize=(20, 12)
    )
else:
    print("缺少必要的数据，跳过绘图")


# %% Cell: 额外 - 双向对比摘要图

def plot_bidirectional_summary(all_stats, figsize=(16, 10)):
    """
    绘制双向攻击的对比摘要图
    展示两个攻击方向的共同点和差异
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    # 数据准备
    py_clean = all_stats["Python"]
    py_attack = all_stats["Attack Py→SL"]
    sl_clean = all_stats["Sea Lion"]
    sl_attack = all_stats["Attack SL→Py"]
    
    # 1. 特征数量变化对比
    ax = axes[0, 0]
    categories = ['Active\nFeatures', 'Avg Freq', 'Avg Intensity']
    py_values = [
        (py_clean['freq'] > 0.01).sum(),
        py_clean['freq'].mean(),
        py_clean['mean'].mean()
    ]
    py_attack_values = [
        (py_attack['freq'] > 0.01).sum(),
        py_attack['freq'].mean(),
        py_attack['mean'].mean()
    ]
    sl_values = [
        (sl_clean['freq'] > 0.01).sum(),
        sl_clean['freq'].mean(),
        sl_clean['mean'].mean()
    ]
    sl_attack_values = [
        (sl_attack['freq'] > 0.01).sum(),
        sl_attack['freq'].mean(),
        sl_attack['mean'].mean()
    ]
    
    x = np.arange(len(categories))
    width = 0.2
    
    ax.bar(x - 1.5*width, py_values, width, label='Python Clean', color='tab:orange', alpha=0.8)
    ax.bar(x - 0.5*width, py_attack_values, width, label='Python Attacked', color='tab:red', alpha=0.8)
    ax.bar(x + 0.5*width, sl_values, width, label='Sea Lion Clean', color='tab:blue', alpha=0.8)
    ax.bar(x + 1.5*width, sl_attack_values, width, label='Sea Lion Attacked', color='tab:purple', alpha=0.8)
    
    ax.set_ylabel('Value')
    ax.set_title('Feature Statistics Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    
    # 2. Python→SL: Clean vs Attack 散点
    ax = axes[0, 1]
    py_imp = py_clean['mean'] * py_clean['freq']
    py_att_imp = py_attack['mean'] * py_attack['freq']
    
    mask = (py_clean['freq'] > 0.01) | (py_attack['freq'] > 0.01)
    ax.scatter(py_imp[mask], py_att_imp[mask], alpha=0.5, c='red', s=20, edgecolors='none')
    ax.plot([0, max(py_imp.max(), py_att_imp.max())], [0, max(py_imp.max(), py_att_imp.max())], 
            'k--', alpha=0.5, label='y=x')
    ax.set_xlabel('Clean Python Importance')
    ax.set_ylabel('Attacked Importance')
    ax.set_title('Python: Clean vs Attacked', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. SL→Py: Clean vs Attack 散点
    ax = axes[0, 2]
    sl_imp = sl_clean['mean'] * sl_clean['freq']
    sl_att_imp = sl_attack['mean'] * sl_attack['freq']
    
    mask = (sl_clean['freq'] > 0.01) | (sl_attack['freq'] > 0.01)
    ax.scatter(sl_imp[mask], sl_att_imp[mask], alpha=0.5, c='purple', s=20, edgecolors='none')
    ax.plot([0, max(sl_imp.max(), sl_att_imp.max())], [0, max(sl_imp.max(), sl_att_imp.max())], 
            'k--', alpha=0.5, label='y=x')
    ax.set_xlabel('Clean Sea Lion Importance')
    ax.set_ylabel('Attacked Importance')
    ax.set_title('Sea Lion: Clean vs Attacked', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. 共享特征分析 (Python攻击)
    ax = axes[1, 0]
    py_freq = py_clean['freq']
    sl_freq = sl_clean['freq']
    py_att_freq = py_attack['freq']
    
    # 计算与目标类的相似度变化
    similarity_clean = np.corrcoef(py_freq, sl_freq)[0, 1]
    similarity_attack = np.corrcoef(py_att_freq, sl_freq)[0, 1]
    
    ax.bar(['Clean\nPython vs\nSea Lion', 'Attacked\nPython vs\nSea Lion'], 
           [similarity_clean, similarity_attack], 
           color=['tab:orange', 'tab:red'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Feature Freq Correlation')
    ax.set_title('Python→Sea Lion: Target Similarity', fontweight='bold')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    
    # 添加数值标注
    for i, v in enumerate([similarity_clean, similarity_attack]):
        ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold', fontsize=11)
    
    # 5. 共享特征分析 (Sea Lion攻击)
    ax = axes[1, 1]
    sl_att_freq = sl_attack['freq']
    
    similarity_clean_sl = np.corrcoef(sl_freq, py_freq)[0, 1]
    similarity_attack_sl = np.corrcoef(sl_att_freq, py_freq)[0, 1]
    
    ax.bar(['Clean\nSea Lion vs\nPython', 'Attacked\nSea Lion vs\nPython'], 
           [similarity_clean_sl, similarity_attack_sl], 
           color=['tab:blue', 'tab:purple'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Feature Freq Correlation')
    ax.set_title('Sea Lion→Python: Target Similarity', fontweight='bold')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate([similarity_clean_sl, similarity_attack_sl]):
        ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold', fontsize=11)
    
    # 6. 攻击强度对比
    ax = axes[1, 2]
    
    # 计算L2距离变化
    py_shift = np.linalg.norm(py_att_imp - py_imp)
    sl_shift = np.linalg.norm(sl_att_imp - sl_imp)
    
    # 与目标类的距离变化
    py_to_sl_clean = np.linalg.norm(py_imp - sl_imp)
    py_to_sl_attack = np.linalg.norm(py_att_imp - sl_imp)
    
    sl_to_py_clean = np.linalg.norm(sl_imp - py_imp)
    sl_to_py_attack = np.linalg.norm(sl_att_imp - py_imp)
    
    categories = ['Feature Shift\nMagnitude', 'Distance to\nTarget (Clean)', 'Distance to\nTarget (Attack)']
    py_vals = [py_shift, py_to_sl_clean, py_to_sl_attack]
    sl_vals = [sl_shift, sl_to_py_clean, sl_to_py_attack]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax.bar(x - width/2, py_vals, width, label='Python→Sea Lion', color='tab:red', alpha=0.8)
    ax.bar(x + width/2, sl_vals, width, label='Sea Lion→Python', color='tab:purple', alpha=0.8)
    
    ax.set_ylabel('L2 Norm')
    ax.set_title('Attack Magnitude Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Bidirectional Attack Analysis Summary', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    
    # 打印文字摘要
    print("\n" + "="*60)
    print("双向攻击分析摘要")
    print("="*60)
    print(f"\n1. Python → Sea Lion 攻击:")
    print(f"   - 攻击前与目标类相似度: {similarity_clean:.4f}")
    print(f"   - 攻击后与目标类相似度: {similarity_attack:.4f}")
    print(f"   - 相似度提升: {similarity_attack - similarity_clean:+.4f}")
    print(f"   - 特征空间移动距离: {py_shift:.4f}")
    
    print(f"\n2. Sea Lion → Python 攻击:")
    print(f"   - 攻击前与目标类相似度: {similarity_clean_sl:.4f}")
    print(f"   - 攻击后与目标类相似度: {similarity_attack_sl:.4f}")
    print(f"   - 相似度提升: {similarity_attack_sl - similarity_clean_sl:+.4f}")
    print(f"   - 特征空间移动距离: {sl_shift:.4f}")
    
    if similarity_attack > similarity_clean:
        print(f"\n✓ 结论: Python→Sea Lion 攻击成功将特征推向目标类")
    if similarity_attack_sl > similarity_clean_sl:
        print(f"✓ 结论: Sea Lion→Python 攻击成功将特征推向目标类")


# %% Cell: 绘制双向摘要图
print("\n" + "="*60)
print("绘制: 双向攻击对比摘要图")
print("="*60)

if len(all_stats) >= 4:
    plot_bidirectional_summary(all_stats, figsize=(18, 12))
else:
    print("数据不完整，跳过摘要图绘制")


# %% Cell: 保存结果 (可选)

# 保存统计数据供后续分析
import pickle

save_path = f"results/shift_analysis_{LAYER_NAME}.pkl"
os.makedirs("results", exist_ok=True)

with open(save_path, 'wb') as f:
    pickle.dump(all_stats, f)

print(f"\n✅ 统计数据已保存至: {save_path}")
print("\n分析完成！")
