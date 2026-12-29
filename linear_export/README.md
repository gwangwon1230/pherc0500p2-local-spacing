# A six-voxel TIFXYZ export for bilinear sampling

This experiment asks how closely a regular grid can reproduce the source surface **between grid vertices**. It keeps the local spacing map, grid dimensions, pitch and missing vertices fixed. Only the 3D coordinates change.

Use the fitted [native surface](matched/native/surface.tifxyz) or [T2 surface](matched/t2/surface.tifxyz) as a separate alternative to the corresponding [original export](../results). Keep each set of three XYZ TIFFs together with its own `meta.json`. The alternative shares the earlier grid's identifier. Keep versions in separate folders and avoid registering both under the same ID. Preserve the original data and any annotation transforms.

## Which export works best?

The primary measure is mean absolute error (MAE) in 8-bit CT gray levels at center-layer pixel centers. Lower is better. The comparison uses the same valid pixels for all three methods in each row.

| Input | Pixels | Blocks with data | Earlier export (v1) | Bilinear nodes only | Fitted grid | MAE reduction vs v1 |
|---|---:|---:|---:|---:|---:|---:|
| Native | 138,218 | 10 of 11 | 2.70248 | **0.43543** | 0.44323 | 83.6% |
| T2 | 141,851 | 11 of 11 | 1.07010 | 0.53439 | **0.46829** | 56.2% |

The fitted grid reduced MAE relative to v1 in every populated block. **The simpler node-only method wins on native mean error.** Fitting reduces the 99th percentile there from 6.64 to 4.87 gray levels relative to nodes alone. On T2, fitting has the lowest mean and 99th percentile. Both grids have a lower median error with nodes alone.

[Per-block CSV](comparison.csv) · [Full pixel statistics](matched/third-pixels.json) · [Secondary checks](matched/complete.json)

Block `19_13_22` has zero jointly supported native samples. Its errors are blank. Overall MAEs weight each supported pixel equally. The 280,069 paired comparisons come from two representations of **one segment** of PHerc0500P2, `20250611171318-z_dbg_gen_00440_inp_hr`, volume `20250820143440`, at 9.362 µm per voxel. Neighboring pixels and the two representations are correlated. The [45-segment study](../validation45/README.md) tested the earlier spacing method separately.

## What was compared

- **v1** uses the repository's original triangle-based export. The present experiment reads all output grids bilinearly, including v1. The original report used different probes and interpolation.
- **Bilinear nodes** inverts each accepted source quadrilateral's bilinear UV map at output nodes and interpolates its XYZ coordinates. Local checks can restore v1 coordinates.
- **Fitted grid** starts with those guarded nodes. It minimizes squared XYZ residuals where bilinear interpolation will actually query the output grid. The source coordinates and UV map also use bilinear weights. Each accepted cell has 10 × 10 interior samples on native or 5 × 5 on T2, plus edge samples with 8% of the initial weight. A regularizer of 0.04 and 18 projected updates limit deformation. No CT values enter the geometric fit.

[The fitter](fit_grid.py) checks edge lengths and both triangulations, restoring local coordinates on failed checks. Its 0.63-voxel limit applies to the fitting step relative to the guarded nodes, before final restoration. The largest final displacements from v1 are **2.89 voxels native** and **2.06 T2**. See the [native](matched/native/fit.json) and [T2](matched/t2/fit.json) movement reports.

## How we measured the difference

[The pixel test](pixel_centres.py) models Villa's optional [linear interpolation](https://github.com/ScrollPrize/villa/blob/583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L913-L922) at zero layer offset and unit magnification with no crop. Combining the [canvas origin](https://github.com/ScrollPrize/villa/blob/583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L164-L168), [surface center](https://github.com/ScrollPrize/villa/blob/583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519/volume-cartographer/core/src/QuadSurface.cpp#L102-L117) and [grid transform](https://github.com/ScrollPrize/villa/blob/583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519/volume-cartographer/core/src/QuadSurface.cpp#L380-L394) gives the idealized grid query ((i + 0.5) / 6, (j + 0.5) / 6) for pixel (i, j). We ignore floating-point rounding in the renderer.

1. Select accepted source quads intersecting the chosen CT boxes. Remove multiply covered pixel centers within those quads. Invert the UV map to obtain the bilinear source XYZ reference.
2. Interpolate each output grid at the same pixel center. Keep only complete, supported cells with all four query positions inside the same level-zero CT block, allowing room for trilinear sampling.
3. Sample CT at the reference and the three estimates, then take the absolute intensity difference from the reference. These tests measure consistency with an interpolated source mesh. They cannot establish the true location of the papyrus.

The first [11](matched/pilot-pixels.json) and second [11](matched/pilot-pixels2.json) CT blocks informed development and method selection. The [third set](eval/selection.json) used only T2 geometry for selection. Within each three-block Z band, we excluded both previous choices, required XY Chebyshev distance of at least three blocks from each, and chose the block with the most eligible complete T2 cells. All bands met the distance rule. Ties use lexicographic ZYX order. The [local experiment record](frozen.json) pins the settings, evaluation code and grids before measuring the third set. It is a local record without independent preregistration.

### Additional checks

| Check | Native v1 → fitted | T2 v1 → fitted |
|---|---:|---:|
| Mean 3D error at supported interior probes, voxels | 0.16975 → 0.02359 | 0.05671 → 0.02459 |
| Worse probes / common probes | 14,473 / 173,778 | 179,862 / 837,115 |
| Four-voxel edge step MAE, gray levels | 2.48958 → 1.49497 | 1.63775 → 1.13372 |
| Off-lattice interior MAE, gray levels | 3.04395 → 0.44223 | 0.98083 → 0.40204 |

The [geometry test](validation/linear_check.py) uses 16 Halton points per accepted source quad. The [native](matched/native/quality.json) and [T2](matched/t2/quality.json) reports show unchanged vertex and complete-cell support, no new local fold flags and some inherited warnings. Global intersections remain possible. Two of eleven T2 blocks worsened on the edge test. Direct coordinate lookup had lower edge MAE on both grids. Nodes alone had lower off-lattice interior MAE on both grids.

This is a Python sampling experiment. We have not run the Villa renderer, evaluated its default bicubic mode, tested other layers or measured any change in ink detection or readability.

## Reproduce from the repository root

Tested with CPython 3.14.5 and the [pinned dependencies](../requirements.txt). The first test uses synthetic data only. The fetch commands verify the [original 30 inputs](../inputs.json) and [11 additional 128³ CT blocks](eval/inputs.json), about 71 MB in total. Input hashes were computed locally from the downloaded bytes.

```sh
python -m pip install -r requirements.txt
python -B linear_export/test_grid.py
python -B fetch_inputs.py
python -B linear_export/reproduce.py --fetch-third --run demo
```

For a repeat using cached inputs, run `python -B linear_export/reproduce.py --run check`. Each run needs a fresh folder name. Use `--inputs-only` to stop after verifying the files and selection. The [replay script](reproduce.py) sets the paths for the original [selection code](eval/lock_third.py). It restores the experiment's Windows line endings for hashing the root input manifest and exported grid metadata. Keep the remaining tracked files as checked out with the repository's line-ending rules. Byte checks on the regenerated node-only TIFFs are sensitive to encoder changes.

The replay writes both `nodes` and `matched` under `linear_export/local/<run>/`, followed by the reports. It compares node files, fitted float32 coordinates, metadata scale, support and statistics. For a mesh-only run, fetch with `python -B fetch_inputs.py --mesh-only`, then execute this Python snippet from the repository root. Change `native` to `t2` for the other resolution, or choose `method="nodes"` for the simpler export.

```python
from pathlib import Path
import sys
sys.path.insert(0, "linear_export")
from fit_grid import export

grid = "native"
out = Path("linear_export/local/mesh-example") / grid
print(export(Path("data") / grid, Path("results") / grid, out, method="matched"))
```

## Attribution

Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite). The derived coordinates modify the original meshes as described above. The surfaces and measurements retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) under the [source data license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt). Original code uses the [MIT license](../LICENSE). OpenAI Codex wrote the code and documentation and ran the automated checks. No human validation or upstream endorsement is claimed.
