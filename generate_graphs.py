import matplotlib.pyplot as plt
import numpy as np
import os

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axs = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
fig.suptitle('Experiment 6: Memory Optimization in CUDA - Performance Analysis\nPlatform: NVIDIA Tesla T4 (Compute Capability 7.5)', fontsize=15, fontweight='bold', y=0.98)

# Colors
color_uncoalesced = '#e74c3c'  # Red
color_coalesced = '#2ecc71'    # Green
color_speedup = '#3498db'      # Blue
color_matmul = '#9b59b6'       # Purple

categories = ['Run 1', 'Run 2', 'Run 3', 'Average']
x = np.arange(len(categories))
width = 0.35

# Data
uncoalesced_time = [2.427, 2.010, 2.882, 2.440]
coalesced_time   = [0.825, 0.722, 0.825, 0.791]

uncoalesced_bw = [55.3, 66.8, 46.6, 56.233]
coalesced_bw   = [162.7, 185.9, 162.7, 170.433]

speedup_vals = [2.94, 2.78, 3.49, 3.07]

matmul_time   = [9.204, 7.990, 9.210, 8.801]
matmul_gflops = [233.3, 268.8, 233.2, 245.100]

# 1. Transpose Execution Time
ax1 = axs[0, 0]
rects1 = ax1.bar(x - width/2, uncoalesced_time, width, label='Uncoalesced (Naive)', color=color_uncoalesced, alpha=0.85, edgecolor='black', linewidth=0.8)
rects2 = ax1.bar(x + width/2, coalesced_time, width, label='Coalesced (Shared Mem)', color=color_coalesced, alpha=0.85, edgecolor='black', linewidth=0.8)
ax1.set_title('Matrix Transpose Execution Time (N = 4096)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Execution Time (ms)', fontsize=11)
ax1.set_xticks(x)
ax1.set_xticklabels(categories, fontsize=10)
ax1.legend(frameon=True, facecolor='white', framealpha=0.9)
ax1.set_ylim(0, 3.5)

for rect in rects1:
    h = rect.get_height()
    ax1.annotate(f'{h:.2f} ms', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='semibold')
for rect in rects2:
    h = rect.get_height()
    ax1.annotate(f'{h:.2f} ms', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='semibold')

# 2. Transpose Effective Bandwidth
ax2 = axs[0, 1]
rects3 = ax2.bar(x - width/2, uncoalesced_bw, width, label='Uncoalesced (Naive)', color=color_uncoalesced, alpha=0.85, edgecolor='black', linewidth=0.8)
rects4 = ax2.bar(x + width/2, coalesced_bw, width, label='Coalesced (Shared Mem)', color=color_coalesced, alpha=0.85, edgecolor='black', linewidth=0.8)
ax2.set_title('Matrix Transpose Effective Bandwidth (N = 4096)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Effective Bandwidth (GB/s)', fontsize=11)
ax2.set_xticks(x)
ax2.set_xticklabels(categories, fontsize=10)
ax2.legend(frameon=True, facecolor='white', framealpha=0.9)
ax2.set_ylim(0, 220)

for rect in rects3:
    h = rect.get_height()
    ax2.annotate(f'{h:.1f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='semibold')
for rect in rects4:
    h = rect.get_height()
    ax2.annotate(f'{h:.1f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='semibold')

# 3. Transpose Speedup
ax3 = axs[1, 0]
bars_sp = ax3.bar(categories, speedup_vals, color=color_speedup, width=0.45, alpha=0.85, edgecolor='black', linewidth=0.8)
ax3.axhline(3.07, color='#c0392b', linestyle='--', linewidth=1.5, label='Avg Speedup: 3.07x')
ax3.set_title('Coalesced Transpose Speedup Factor', fontsize=12, fontweight='bold')
ax3.set_ylabel('Speedup (Uncoalesced / Coalesced)', fontsize=11)
ax3.set_ylim(0, 4.2)
ax3.legend(frameon=True, facecolor='white', framealpha=0.9)

for rect in bars_sp:
    h = rect.get_height()
    ax3.annotate(f'{h:.2f}x', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')

# 4. Naive Matrix Multiplication Performance
ax4 = axs[1, 1]
ax4_twin = ax4.twinx()

bar_m1 = ax4.bar(x - width/2, matmul_time, width, label='Execution Time (ms)', color='#f39c12', alpha=0.85, edgecolor='black', linewidth=0.8)
bar_m2 = ax4_twin.bar(x + width/2, matmul_gflops, width, label='Throughput (GFLOPS)', color=color_matmul, alpha=0.85, edgecolor='black', linewidth=0.8)

ax4.set_title('Naive Matrix Multiplication Performance (N = 1024)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Execution Time (ms)', color='#d35400', fontsize=11)
ax4_twin.set_ylabel('Compute Throughput (GFLOPS)', color=color_matmul, fontsize=11)
ax4.set_xticks(x)
ax4.set_xticklabels(categories, fontsize=10)
ax4.set_ylim(0, 12)
ax4_twin.set_ylim(0, 320)

for rect in bar_m1:
    h = rect.get_height()
    ax4.annotate(f'{h:.2f} ms', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='semibold')
for rect in bar_m2:
    h = rect.get_height()
    ax4_twin.annotate(f'{h:.1f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                      textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='semibold')

# Combine legends for twin axis
lines1, labels1 = ax4.get_legend_handles_labels()
lines2, labels2 = ax4_twin.get_legend_handles_labels()
ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper right', frameon=True, facecolor='white', framealpha=0.9)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])

out_dir = r'C:\Users\Asus\.gemini\antigravity\scratch\PGC-03-Memory-Optimization-in-CUDA\assets'
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'performance_graphs.png')
plt.savefig(out_path, dpi=300)
print(f"Graph generated successfully at: {out_path}")
