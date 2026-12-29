# Local spacing correction for PHerc0500P2

This tool fits a two-dimensional map to the measured distances on a papyrus surface. It includes two experimental TIFXYZ grids and a coordinate lookup that samples the original triangles directly. Download [evidence.html](evidence.html) and open it locally for matched before/after maps and every reserved CT block.

The two inputs describe one segment, `20250611171318-z_dbg_gen_00440_inp_hr`, on volume `20250820143440` at 9.362 µm per voxel. The inputs have different sampling densities. The independent unit is a single segment. These results measure geometric fidelity and CT sampling consistency. No model was trained and no text or ink recovery is claimed.

**Additional check on 45 other segments.** Using the same solver and a new interior test, local spacing reduced diagonal error P90 on 45/45 segments and mean CT sampling error on 44/45. The median segment-level CT error fell from 0.6402 to 0.2733 gray levels. [See every result, the exception and the reproduction steps](validation45/README.md). These measurements cover one scan and do not establish reading accuracy.

**Alternative export for bilinear interpolation.** The [two fitted TIFXYZ grids, block table and replay](linear_export/README.md) use the original map of this one segment. Across a third set of CT blocks, fitted grids reduced mean pixel-center intensity error relative to the earlier files by 83.6% on native and 56.2% on T2. A simpler bilinear node export had a slightly lower native mean error. This is a separate Python test of linear sampling. The measurements below still describe the original exports.

## Why this patch

[Villa issue 3153](https://github.com/ScrollPrize/villa/issues/3153) and its [follow-up on residual pitch error](https://github.com/ScrollPrize/villa/issues/3153#issuecomment-8119542243) identified a case in which changing one scale leaves a large spread in local spacing. The original post body was removed before this experiment. The follow-up and the public XYZ data motivated an independent implementation. A [separate release](https://github.com/ScrollPrize/villa/issues/3153#issuecomment-8158127222) addresses PHerc0814. This package addresses PHerc0500P2 only.

The original grid has a nominal step of 20.00 voxels and a median measured edge of 28.05. On T2 the corresponding numbers are 9.22 and 12.99. A single scale repairs much of this discrepancy. Local distortion remains on both grids.

## Results

![Diagonal pitch error on both meshes before and after local fitting](spacing.svg)

| Measurement | Original grid | T2 grid |
|---|---:|---:|
| Complete input cells | 13,053 | 63,868 |
| Cells used for fitting | 11,250 | 54,828 |
| Diagonal error P90, median scale on these cells | 13.90% | 13.26% |
| Diagonal error P90, local map on the same cells | 3.32% | 3.03% |
| Axis error P90, median scale on these cells | 15.54% | 14.58% |
| Axis error P90, local map on the same cells | 3.71% | 3.20% |
| Diagonal error P90, exported grid on its own complete cells | 3.17% | 2.80% |
| Exported triangulated area / full input area | 90.13% | 90.25% |
| Exported triangulated area / selected input area | 97.11% | 96.78% |

Distances are in level-zero voxels. The error for each edge or diagonal is 100 times the absolute difference between the ratio of measured 3D length to predicted flat length and one. The single-scale baseline uses the median of the four axis edges of every complete input cell. Interior edges can occur twice. Diagonals include both directions. Percentiles pool measurements. The error maps show the worse of each cell's two diagonals. Area sums the two 3D triangles of each complete cell and can count overlaps. Area ratios are approximate coverage indicators.

### Testing on CT data

| Reserved block set | Probes | Published scale | Single scale | Local map | Exported grid |
|---|---:|---:|---:|---:|---:|
| Original | 398 | 10.486 | 2.619 | **0.646** | 2.561 |
| T2 | 2,064 | 10.820 | 2.213 | **0.483** | 1.734 |

Entries are mean absolute gray differences on the 0–255 scale. Each probe starts at an original vertex and requests a four-voxel move along a horizontal or vertical edge. The reference point is four voxels along that 3D chord. The two scalar methods divide four by the stated step to determine the fraction to travel on the chord. The local method travels four units in fitted planar coordinates and uses `Surface.at` to recover XYZ from the original triangles. The exported method interpolates the regularized TIFXYZ grid at that same planar coordinate. All methods sample the same CT block by trilinear interpolation in XYZ. The reference is a geometric consistency target derived from the source. It cannot establish whether a source vertex is on the right sheet.

For the first 11 blocks we split Z into 11 bands of three chunks starting at chunk 17. In each band we chose the chunk with the largest number of complete T2 input cells entirely inside its one-voxel margin. This initial test revealed interpolation loss with a coarse output grid. We then fixed the output spacing at six voxels for both grids. In the second set we picked the densest block in each band at least four chunks away in X or Y from the first. The second set was reserved for the final CT check. The surface fit itself uses the full input geometry. This is a within-segment check with spatially correlated probes.

Each probe must be supported by every method and have all required samples in one block. The local map reduced mean error in 11 of 11 reserved blocks for both grids. The exported grid improved 5 of 11 on the original and 6 of 11 on T2. The original grid's exported median error rose from 0.897 to 1.264 even though its mean fell slightly. Prefer direct lookup for CT queries where sub-voxel accuracy matters. The exported grids provide a regular layout for tools that require it.

The exact length of each reference chord is available by construction. Following the original chord for the requested displacement would give zero error for this particular probe. This test measures how well one flat coordinate system approximates that reference across the patch. It does not benchmark all possible surface samplers.

## Reproduce

The repository includes all result files and a SHA-256 manifest with the 30 original public URLs. Only `fetch_inputs.py` uses the network. It downloads 47.7 MB from the official bucket, checks every hash and leaves existing valid files untouched. For the geometry tools alone, use `python -B fetch_inputs.py --mesh-only`. Tested with CPython 3.14.5, NumPy 2.4.4 and opencv-python 4.13.0.92 on Windows x64. Use an environment with those dependencies, as specified in [requirements.txt](requirements.txt). Run from the repository root.

```sh
python -B fetch_inputs.py
python -B test_patch.py
python -B regrid.py data/native rerun/native --step 6
python -B regrid.py data/t2 rerun/t2 --step 6
python -B check_ct.py data rerun
```

Use a fresh output directory each time. The two reconstruction commands refuse existing destinations. The check writes two new JSON reports per grid. The supplied `evidence.py` regenerates the HTML report from the included `results` directory. `test_patch.py` checks the bundled results, 30 input digests, discontinuities, overlapping triangles, axis order and real-data samples.

### Direct lookup

Coordinates are column and row in the destination grid. A unit step is six level-zero voxels in the bundled outputs. `Surface.at` returns XYZ in original volume coordinates. Missing and conflicting lookups yield NaN. The direct surface covers accepted triangles. Code requiring the more conservative exported footprint should also check the four surrounding vertices of the exported mesh.

```python
from pathlib import Path
import numpy as np
from regrid import read_mesh
from sample_uv import Surface

p, _ = read_mesh(Path("data/t2"))
with np.load("results/t2/correspondence.npz", allow_pickle=False) as m:
    uv, accepted = m["destination_xy"], m["accepted"]
surface = Surface(p, uv, accepted)
j, i = np.argwhere(accepted)[len(np.argwhere(accepted)) // 2]
query = (uv[j, i] + uv[j, i+1] + uv[j+1, i+1]) / 3
print(surface.at(query[None, :]))
```

## Method and files

1. Read the three single-channel float32 TIFFs. Missing vertices have coordinates (-1, -1, -1). Use only complete cells with plausible edge, diagonal, area and normal agreement. The explicit gates are in `metric` in `regrid.py`.
2. At each selected cell, estimate two centered tangents and the positive square root of their Gram matrix. Alternate local planar rotation fitting and a cosine-transform Poisson solve for 24 iterations. Exclude inverted or nearly collapsed fitted triangles.
3. Sample a regular grid by barycentric interpolation with the top-left to bottom-right diagonal. Exclude ambiguous hits, overly long connections and inverse footprints that cross rejected cells. Preserve missing areas. No CT values are used to optimize the map.
4. For fractional grid queries, `sample_uv.py` indexes the original fitted triangles and avoids interpolating the exported grid again.

Each `results/<grid>` directory contains `surface.tifxyz` with three XYZ TIFFs and metadata, a `correspondence.npz` with backward grid indices (`source_xy`), forward vertex coordinates (`destination_xy`) and the accepted face mask, plus `metrics.json`, `ct_check.json` and `ct_reserved.json`. Grid coordinates use XY order. Raw CT blocks use ZYX memory order and are 128 × 128 × 128 unsigned bytes each.

Keep the original data. The outputs have holes, different pixel coordinates and a different origin. Existing annotations cannot be overlaid unchanged. The sampler checks ambiguous query locations but does not prove global injectivity, remove folds in the papyrus, or reconstruct missing tissue. The regular TIFXYZ outputs round-trip through this implementation. Integration in VC3D, full-stack rendering and effects on ink inference remain untested.

## Attribution and release status

The [Vesuvius Challenge data page](https://scrollprize.org/data#how-to-cite) credits Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. The source data and the derived surface and measurement data, plots and maps use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [bucket license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [object manifest](inputs.json). Original input objects are fetched directly from that bucket. Derived files reparameterize the meshes, omit uncertain regions and report measurements.

OpenAI Codex generated the implementation, ran the experiments and prepared the analysis and documentation. Testing was automated. This independent project makes no claim of human validation, upstream approval or integration with Villa. The Python source is covered by the [MIT license](LICENSE). The research data retain the separate terms above.
