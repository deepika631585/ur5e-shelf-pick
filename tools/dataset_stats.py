#!/usr/bin/env python3
"""Shows how close the two items are to each other in a dataset.

    python3 tools/dataset_stats.py ~/shelf_pick_data/train/labels.json ~/shelf_pick_data/test/labels.json

I used it to find out why the first model missed the box when it stood next to
the can: the first training set never had the items closer than about 6 cm.
"""

import json
import sys

# half widths along the shelf (y) from scene.yaml: can radius, box width / 2
HALF_Y = {'cola_can': 0.033, 'snack_box': 0.045}
UPPER_SHELF_Z = 0.6     # item centres above this are on the upper shelf


def main(paths):
    for path in paths:
        with open(path) as f:
            samples = json.load(f)['samples']
        same, upper, gaps = 0, 0, []
        for s in samples:
            p = s.get('poses', {})
            if 'cola_can' not in p or 'snack_box' not in p:
                continue
            c, b = p['cola_can'], p['snack_box']
            if abs(c[2] - b[2]) < 0.05:                 # same shelf level
                same += 1
                upper += c[2] > UPPER_SHELF_Z
                gaps.append(abs(c[1] - b[1]) - HALF_Y['cola_can'] - HALF_Y['snack_box'])
        print(f'{path}: {len(samples)} scenes')
        print(f'  both items on the same shelf: {same}  (both on the upper shelf: {upper})')
        if gaps:
            gaps.sort()
            buckets = [(0.00, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 9.0)]
            hist = ', '.join(f'{lo * 100:.0f}-{hi * 100:.0f} cm: {sum(lo <= g < hi for g in gaps)}'
                             if hi < 9 else f'>{lo * 100:.0f} cm: {sum(g >= lo for g in gaps)}'
                             for lo, hi in buckets)
            print(f'  edge gap on the same shelf: smallest {gaps[0] * 100:.1f} cm; {hist}')


if __name__ == '__main__':
    main(sys.argv[1:] or ['labels.json'])
