"""Figure of analysis/item179_read.py's read.json (ANALYSIS; experiments_md T05 item 179): the two scan-pattern detectors, layer by
layer, recorded Pandar64 cloud (T) against the scan-pattern cloud they were trained on (S), as trained and under AdaBN.

    python analysis/item179_figure.py --json /storage/item179/read.json --out <file.png>
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SEEDS = ('666', '667')
STATES = (('stored', 'As trained', '#257de0'), ('own', 'AdaBN', '#f47230'))
DETECTORS = (('cp', 'CenterPoint'), ('ia', 'IA-SSD'))
NAMES = dict(conv_input='input', conv1='conv 1', conv2='conv 2', conv3='conv 3', conv4='conv 4', conv_out='conv out', bev_block='BEV\ndown',
             bev_up='BEV\nup', head_shared='head', sa1_max='1\nmax', sa1='1\nout', sa2_max='2\nmax', sa2='2\nout', sa3_max='3\nmax', sa3='3\nout',
             sa4='4\nout', sa6_max='6\nmax', sa6='6\nout')
INK, SOFT = '#191919', '#666666'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', default='/storage/item179/read.json')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    data = json.load(open(args.json))
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#bbbbbb', 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': SOFT, 'ytick.color': SOFT})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2), sharey='row')
    for c, (key, title) in enumerate(DETECTORS):
        layers = list(data['%s_scan_666' % key]['layers'])
        x = np.arange(len(layers))
        for state, label, color in STATES:
            shift = np.array([[data['%s_scan_%s' % (key, s)]['layers'][l]['T-S'][state]['level'] for l in layers] for s in SEEDS])
            height = np.array([[data['%s_scan_%s' % (key, s)]['layers'][l]['height']['T %s' % state] /
                                data['%s_scan_%s' % (key, s)]['layers'][l]['height']['S %s' % state] for l in layers] for s in SEEDS])
            for ax, y in ((axes[0, c], shift), (axes[1, c], height)):
                ax.plot(x, y.mean(0), color=color, lw=2, zorder=3, label=label)
                for row in y:
                    ax.plot(x, row, 'o', color=color, ms=5, mec='white', mew=0.8, zorder=4)
        axes[0, c].set_title(title, loc='left', fontsize=11, color=INK)
        axes[1, c].axhline(1, color=SOFT, lw=1, zorder=1)
        for ax in axes[:, c]:
            ax.set_xticks(x)
            ax.set_xticklabels([NAMES[l] for l in layers], fontsize=8)
            ax.grid(axis='y', color='#e6e6e6', lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
    axes[0, 0].set_ylim(0)
    axes[0, 0].set_ylabel('Shift of a car\'s activations\n(sd over cars)')
    axes[1, 0].set_ylabel('Mean activation on cars,\nPandar64 cloud / training cloud')
    axes[0, 0].legend(frameon=False, loc='upper left')
    fig.text(0.01, 0.005, 'Same 7,411 cars, detectors trained on the nuScenes-32 scan pattern. Dots: seeds 666 and 667. Lines: their mean. '
             'IA-SSD "max": right after a max pooling.', fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(args.out, dpi=170)


if __name__ == '__main__':
    main()
