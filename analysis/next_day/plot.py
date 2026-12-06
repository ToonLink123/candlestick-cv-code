import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prices import HERE

R = HERE / 'results'
d = json.loads((R / 'daily_panel.json').read_text())
a = json.loads((R / 'archived_scores.json').read_text())
m = d['metrics']
rows = [('Always "up"', 'always_up', '#999999'), ('LightGBM (numbers)', 'lightgbm', '#4c72b0'),
        ('Logistic regression (numbers)', 'logistic', '#4c72b0'), ('ResNet-18: candles only', 'resnet18_C', '#dd8452'),
        ('ResNet-18: candles + volume + MAs/BB', 'resnet18_CVI', '#c44e52'), ('Last candle green -> up', 'last_candle_green', '#999999'),
        ('Textbook pattern rules*', 'rule_patterns', '#2ca02c'), ('Patterns read by the CNN*', 'image_patterns', '#2ca02c')]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={'width_ratios': [1.35, 1]})
ax = axes[0]
for i, (lab, k, c) in enumerate(rows):
    acc, base = m[k]['accuracy'], m[k]['always_up_same_rows']
    ax.barh(i, acc, color=c)
    ax.plot([base, base], [i - 0.4, i + 0.4], color='k', lw=1.5)
    ax.text(max(acc, base) + 0.003, i, f"{acc:.1%}  (n={m[k]['n']:,})", va='center', fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=9); ax.invert_yaxis()
ax.set_xlim(0.44, 0.59); ax.set_xlabel('accuracy: is the next close higher than today?\nblack tick = always "up" on the same days;  * = scored only on days with a signal', fontsize=9)
ax.set_title(f"Trained for one day: {m['always_up']['n']:,} test stock-days, {d['stocks_scored']} stocks, 2023-26", fontsize=10)
ax = axes[1]
o = a['methods']
labs = [('Original 5-day CNN', 'original_cnn', '#c44e52'), ('Original LightGBM', 'original_lightgbm', '#4c72b0'),
        ('Original logistic reg.', 'original_logreg', '#4c72b0'), ('Always "up"', 'always_up', '#999999')]
for i, (lab, k, c) in enumerate(labs):
    ax.bar(i, o[k]['accuracy'], color=c)
    ax.text(i, o[k]['accuracy'] + 0.002, f"{o[k]['accuracy']:.1%}", ha='center', fontsize=8)
ax.set_xticks(range(len(labs))); ax.set_xticklabels([l[0] for l in labs], rotation=15, fontsize=8.5)
ax.set_ylim(0.50, 0.57); ax.set_ylabel('next-day accuracy')
ax.set_title(f"The report's 5-day models, scored on the next day\n({o['always_up']['n']:,} saved test charts with 5-day moves > 1%)", fontsize=10)
for s in ('top', 'right'):
    axes[0].spines[s].set_visible(False); axes[1].spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(R / 'next_day.png', dpi=140)
print('wrote', R / 'next_day.png')
