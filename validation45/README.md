# Checking the other 45 PHerc0500P2 segments

On the 45 segments outside the original pilot, local spacing reduced the 90th percentile of diagonal error in all 45 comparisons. It also reduced mean CT intensity error for a four-voxel move inside a triangle on **44 of 45** segments. Segment 20250611153346 went the other way. If your application uses only a small patch, check it locally.

![Matched CT error on 45 additional segments](interior-errors.svg)

## What changed in this check

The method is the same one used for the [first segment](https://github.com/gwangwon1230/pherc0500p2-local-spacing/tree/a8d8c0059ec42fd32dd4b16f79810d1bbfc9962e). The first experiment followed mesh edges. Here, each measurement starts **inside** an input triangle and follows an oblique chord. The test excludes the pilot segment 20250611171318 and includes every other native 9.362 µm mesh in the PHerc0500P2 segment listing on 29 December 2026. Each uses the same volume, 20250820143440. There are 45 segment identifiers, but the regions can overlap. These are repeated measurements within a single scan.

| Median across 45 segment-level results | One spacing per segment | Local map |
|---|---:|---:|
| Diagonal spacing error, 90th percentile on matched cells | 4.3274% | 1.3467% |
| Mean distance to the target point in voxels | 0.07170 | 0.03186 |
| Mean absolute CT error on a 0–255 scale | 0.6402 | 0.2733 |

The median gives each segment equal influence. Pooling all 5,164 supported probes instead gives mean absolute CT errors of 1.6954 and 0.4210. The accepted triangles cover a median 97.76% of each original mesh by 3D area, ranging from 92.45% to 100%. The solver accepted 706,493 of 723,491 complete cells in total. The area measures the accepted input triangles before rasterization. It can count overlapping areas more than once.

**The exception.** On segment 20250611153346, 119 supported probes in block ZYX (39, 11, 7) gave mean position errors of 0.03632 and 0.04557 voxels. The CT errors rose from 0.2669 to 0.2926 even though diagonal error across that segment fell from 4.3274% to 1.5080%. A better segment-wide metric need not identify the better method in a particular block. That block also appeared in the original study. There are 42 distinct blocks here because two blocks appear for more than one of the 45 segments.

## Matched comparison

1. Use the released solver and its existing face filters. Compute the baseline per segment as the median length of the four axis edges of all complete cells. Compute diagonal errors for both methods on exactly the same accepted cells.
2. Split each accepted quad along the top-left to bottom-right diagonal. For each triangle, order the vertices as top-left, remaining corner, bottom-right. Take a start at barycentric weights (0.60, 0.30, 0.10). Aim at (0.15, 0.40, 0.45). The vector between the two points has grid length sqrt(0.45² + 0.35²).
3. The reference moves four voxels along this 3D chord. The baseline estimates chord length using the median spacing. The local method uses fitted planar length and queries the original triangle index at the mapped point, with six voxels per destination grid step.
4. Select one block per segment by the highest count of reference points supporting trilinear interpolation. Ties use ascending XYZ order. No CT intensities or candidate errors enter this choice. Keep a probe only if it is in range for all methods and all three samples can be interpolated in that block. There were 5,182 candidate probes and 5,164 matched probes.
5. Compute Euclidean distance and absolute trilinearly sampled intensity differences against the reference. [The CSV](segment_results.csv) lists every segment, block, coverage and error.

These are consistency checks against input geometry. They do not establish correct sheet selection, ink legibility, or performance on another scroll. They exercise the direct sampler. They do not measure the additional interpolation error from a newly exported TIFXYZ grid. No part of this check depends on manual annotations.

## Reproduce

Use the [requirements](../requirements.txt) in a Python environment with NumPy and OpenCV. From the repository root, run

```text
python -B validation45/get_data.py
python -B validation45/test_interiors.py
python -B validation45/interiors.py
python -B validation45/figure.py
```

The first command fetches missing data and checks 222 objects totaling 104,246,432 bytes against [the mesh manifest](inputs.json) and [the CT manifest](volumes.json). The remaining commands are offline. Compare the regenerated `reproduced.csv` with `segment_results.csv`. A second run on the same machine matched byte for byte. Minor floating-point differences are possible with different builds. The plot script uses the published CSV.

The data are from Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite). The measurements, plot and source data are covered by [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The Python code uses the [MIT license](../LICENSE). OpenAI Codex generated the validation code and documentation and ran these tests automatically. There has been no independent human review.
