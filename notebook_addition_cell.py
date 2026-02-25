# ============================================================================
# 添加到 python_sea_lion_sae_vis.ipynb 的新 Cell（放在两个 plot_attack_shift 调用之后）
# 功能：双向 Top Feature Shift 对比图
# ============================================================================

print("\n" + "="*60)
print("Step 3.5: 双向 Top Feature Shift 对比分析")
print("="*60)

def plot_bidirectional_shift_comparison(all_stats):
    """
    对比 Python→SeaLion 和 SeaLion→Python 的 Top Feature Shift
    看两次攻击中特征变化是否一致
    """
    # 获取两个方向的 shift 数据
    py_clean = all_stats["Python"]
    py_attack = all_stats["Attack Py→SL"]
    sl_clean = all_stats["Sea Lion"]
    sl_attack = all_stats["Attack SL→Py"]
    
    # 计算重要性
    py_clean_imp = py_clean['mean'] * py_clean['freq']
    py_attack_imp = py_attack['mean'] * py_attack['freq']
    sl_clean_imp = sl_clean['mean'] * sl_clean['freq']
    sl_attack_imp = sl_attack['mean'] * sl_attack['freq']
    
    # 计算两个方向的 shift
    shift_py2sl = py_attack_imp - py_clean_imp  # Python→SeaLion 的变化
    shift_sl2py = sl_attack_imp - sl_clean_imp  # SeaLion→Python 的变化
    
    # 找出每个方向的 Top 10 变化特征（增强+抑制各5个）
    def get_top10_indices(shift):
        enhanced = np.where(shift > 0)[0]
        suppressed = np.where(shift < 0)[0]
        top_enhanced = enhanced[np.argsort(shift[enhanced])[::-1][:5]]
        top_suppressed = suppressed[np.argsort(shift[suppressed])[:5]]
        return np.concatenate([top_enhanced, top_suppressed])
    
    top_py2sl = get_top10_indices(shift_py2sl)
    top_sl2py = get_top10_indices(shift_sl2py)
    
    # 合并所有重要特征（去重）
    all_important = np.unique(np.concatenate([top_py2sl, top_sl2py]))
    
    # 创建对比图
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # --- 左上: Python→SeaLion 的 Top 10 ---
    ax = axes[0, 0]
    x = np.arange(len(top_py2sl))
    colors = ['green' if shift_py2sl[i] > 0 else 'red' for i in top_py2sl]
    bars = ax.barh(x, shift_py2sl[top_py2sl], color=colors, alpha=0.7)
    ax.set_yticks(x)
    ax.set_yticklabels([f"F{i}" for i in top_py2sl], fontsize=9)
    ax.set_xlabel('Importance Change (Attack - Clean)', fontsize=11)
    ax.set_title('Python→SeaLion: Top 10 Feature Shifts', fontsize=13, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.grid(axis='x', alpha=0.3)
    
    # 添加数值标注
    for i, (idx, bar) in enumerate(zip(top_py2sl, bars)):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:+.3f}', ha='left' if width > 0 else 'right',
                va='center', fontsize=8, fontweight='bold')
    
    # --- 右上: SeaLion→Python 的 Top 10 ---
    ax = axes[0, 1]
    x = np.arange(len(top_sl2py))
    colors = ['green' if shift_sl2py[i] > 0 else 'red' for i in top_sl2py]
    bars = ax.barh(x, shift_sl2py[top_sl2py], color=colors, alpha=0.7)
    ax.set_yticks(x)
    ax.set_yticklabels([f"F{i}" for i in top_sl2py], fontsize=9)
    ax.set_xlabel('Importance Change (Attack - Clean)', fontsize=11)
    ax.set_title('SeaLion→Python: Top 10 Feature Shifts', fontsize=13, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.grid(axis='x', alpha=0.3)
    
    for i, (idx, bar) in enumerate(zip(top_sl2py, bars)):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:+.3f}', ha='left' if width > 0 else 'right',
                va='center', fontsize=8, fontweight='bold')
    
    # --- 左下: 双向 Shift 散点对比 ---
    ax = axes[1, 0]
    
    # 对所有重要特征，绘制两个方向的 shift 对比
    ax.scatter(shift_py2sl[all_important], shift_sl2py[all_important], 
               alpha=0.6, s=100, c='steelblue', edgecolors='black', linewidth=0.5)
    
    # 标注重叠的特征（在两个方向都是 Top）
    overlap = np.intersect1d(top_py2sl, top_sl2py)
    for idx in overlap:
        ax.annotate(f'F{idx}', 
                    (shift_py2sl[idx], shift_sl2py[idx]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=9, fontweight='bold', color='red',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    ax.plot([-0.5, 0.5], [-0.5, 0.5], 'k--', alpha=0.5, label='y=x (symmetric)')
    ax.plot([-0.5, 0.5], [0.5, -0.5], 'r--', alpha=0.3, label='y=-x (opposite)')
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Python→SeaLion Shift', fontsize=11)
    ax.set_ylabel('SeaLion→Python Shift', fontsize=11)
    ax.set_title('Bidirectional Shift Correlation\n(Red labels: Overlapping Top Features)', 
                 fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # --- 右下: 重叠特征对比表格 ---
    ax = axes[1, 1]
    ax.axis('off')
    
    if len(overlap) > 0:
        table_data = []
        for idx in overlap:
            table_data.append([
                f"F{idx}",
                f"{shift_py2sl[idx]:+.4f}",
                f"{shift_sl2py[idx]:+.4f}",
                "Same" if np.sign(shift_py2sl[idx]) == np.sign(shift_sl2py[idx]) else "Opposite"
            ])
        
        table = ax.table(cellText=table_data,
                         colLabels=['Feature', 'Py→SL Shift', 'SL→Py Shift', 'Direction'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0.1, 0.3, 0.8, 0.6])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # 高亮表头
        for i in range(4):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax.set_title(f'Overlapping Top Features ({len(overlap)} features)\n'
                     f'in both attack directions', 
                     fontsize=13, fontweight='bold', y=0.95)
    else:
        ax.text(0.5, 0.5, 'No Overlapping Top Features', 
                ha='center', va='center', fontsize=14, style='italic')
    
    plt.suptitle('Bidirectional Feature Shift Comparison', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    
    # 打印分析摘要
    print("\n" + "="*60)
    print("双向 Feature Shift 分析摘要")
    print("="*60)
    print(f"\nPython→SeaLion Top 10 特征: {top_py2sl}")
    print(f"SeaLion→Python Top 10 特征: {top_sl2py}")
    print(f"\n重叠特征数量: {len(overlap)}")
    if len(overlap) > 0:
        print(f"重叠特征: {overlap}")
        same_dir = sum(1 for idx in overlap if np.sign(shift_py2sl[idx]) == np.sign(shift_sl2py[idx]))
        print(f"同向变化: {same_dir}/{len(overlap)}")
        print(f"反向变化: {len(overlap) - same_dir}/{len(overlap)}")
    
    # 计算整体相关性
    corr = np.corrcoef(shift_py2sl[all_important], shift_sl2py[all_important])[0, 1]
    print(f"\n两个方向 Shift 的相关性: {corr:.4f}")
    if abs(corr) > 0.5:
        print("→ 两次攻击的特征变化存在显著关联")
    else:
        print("→ 两次攻击的特征变化相对独立")
    
    return {
        'top_py2sl': top_py2sl,
        'top_sl2py': top_sl2py,
        'overlap': overlap,
        'correlation': corr
    }

# 运行对比分析
comparison_results = plot_bidirectional_shift_comparison(all_stats)
