import asyncio, json, os, subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from common import OUT

FIG = os.path.join(OUT, 'figs'); VD = os.path.join(OUT, 'video'); os.makedirs(VD, exist_ok=True)
S = json.load(open(os.path.join(OUT, 'summary.json')))
mt = {r['model']: r for r in S['matched_test']}
pc, ps = S['pattern_cnn'], S['pattern_strategy']
bull = ps['rules_signal_all']['bull_hit']; base = ps['base_all']; bear_up = 1 - ps['rules_signal_all']['bear_hit']
cnn, lg, au = mt['sp500_up'], mt['lgbm'], mt['always_up']
VOICE = os.environ.get('VOICE', 'en-US-AndrewNeural')

SLIDES = [
    dict(title='Can Candlestick Charts Predict Stock Price Movements?', sub='Eshan Agarwal  ·  ECE 4554/5554 Computer Vision, Virginia Tech',
         img='dataset_samples.png',
         say="Can a computer vision model look at a candlestick chart and tell where a stock is headed next? "
             "I'm Eshan Agarwal, and this is my computer vision project."),
    dict(title='The question', img='render_variants.png',
         say="Traders read candlestick charts for bullish and bearish patterns. But do these pictures actually contain information about the future? "
             "I tested it on one point three seven million charts of S and P 500 stocks, plus charts I rendered myself."),
    dict(title='Our approach', img='pipeline.png',
         say="I fine-tuned an ImageNet-pretrained ResNet-18 in stages. First: can it recognize textbook patterns? "
             "Second: do those patterns predict the next five days? Third: can it predict the direction straight from the chart, "
             "compared with LightGBM and other models that see the same data as numbers?"),
    dict(title=f'Experiment 1: pattern recognition works ({pc["acc"]:.1%} accuracy)', img='gradcam_patterns.png',
         say=f"Recognition is the easy part. Across eight pattern classes, the network is {pc['acc']*100:.0f} percent accurate on unseen stocks and years, "
             "and Grad-CAM shows it looks right at the last few candles, exactly where each pattern lives."),
    dict(title='Experiment 2: but patterns do not predict the future', img='pattern_strategy.png',
         say=f"But the patterns themselves don't help. After a bullish pattern, prices rose {bull*100:.0f} percent of the time. "
             f"After a bearish pattern, they still rose {bear_up*100:.0f} percent of the time. The base rate is {base*100:.0f} percent."),
    dict(title='Experiment 3 & 4: direct prediction vs. numbers', img='main_comparison.png',
         say=f"Predicting direction directly is just as hard. On 2023 to 2026 test data, the CNN's AUC was {cnn['auc']:.3f}, where 0.5 is a coin flip, "
             f"and LightGBM on the raw numbers scored {lg['auc']:.3f}. Neither beat simply guessing 'up' on accuracy. "
             "Adding volume, moving averages, or longer windows didn't change that."),
    dict(title='What does the network look at?', img='gradcam_mean_sp500_up.png',
         say="Unlike the pattern network, the up-down network does not focus on the last few candles. Its attention spreads over the whole chart, "
             "especially where the window starts, which encodes the recent trend. And whatever it learned from 2010 to 2021 did not carry over to later years."),
    dict(title='Takeaway', img='teaser.png',
         say="So, a CNN can see candlestick patterns almost perfectly, but seeing them is not the same as profiting from them. "
             "That's what efficient markets predict. Next steps would be longer horizons and combining charts with news. Thanks for watching!"),
]


def slide_png(i, sl):
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor('white')
    fig.text(0.04, 0.92, sl['title'], fontsize=30, weight='bold', color='#1a1a2e', va='center')
    if 'sub' in sl:
        fig.text(0.04, 0.855, sl['sub'], fontsize=17, color='#555555', va='center')
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.82, 0.82], color='#c44e52', lw=3))
    img = mpimg.imread(os.path.join(FIG, sl['img']))
    ax = fig.add_axes([0.04, 0.06, 0.92, 0.72]); ax.imshow(img); ax.axis('off')
    fig.text(0.96, 0.025, 'ECE 5554 · Eshan Agarwal', fontsize=11, color='#999999', ha='right')
    p = os.path.join(VD, f'slide_{i:02d}.png'); fig.savefig(p); plt.close(fig)
    return p


async def tts(text, path):
    import edge_tts
    await edge_tts.Communicate(text, VOICE, rate='+11%').save(path)


def dur(p):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p]).decode())


def main():
    segs, script = [], []
    for i, sl in enumerate(SLIDES):
        png = slide_png(i, sl); mp3 = os.path.join(VD, f'say_{i:02d}.mp3')
        asyncio.run(tts(sl['say'], mp3))
        d = dur(mp3) + 0.35
        seg = os.path.join(VD, f'seg_{i:02d}.mp4')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-loop', '1', '-i', png, '-i', mp3, '-af', 'apad', '-t', f'{d:.2f}',
                        '-c:v', 'libx264', '-tune', 'stillimage', '-pix_fmt', 'yuv420p', '-r', '30', '-vf', 'scale=1920:1080',
                        '-c:a', 'aac', '-b:a', '160k', '-ar', '44100', seg], check=True)
        segs.append(seg); script.append(f'[{sl["title"]}] ({d:.1f}s)\n{sl["say"]}\n')
    lst = os.path.join(VD, 'list.txt'); open(lst, 'w').write(''.join(f"file '{s}'\n" for s in segs))
    out = os.path.join(VD, 'candlestick_project_video.mp4')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out], check=True)
    open(os.path.join(VD, 'narration_script.txt'), 'w').write('\n'.join(script))
    print('video', out, 'duration %.1fs' % dur(out))


if __name__ == '__main__':
    main()
