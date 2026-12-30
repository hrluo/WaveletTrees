# Implementation checks

Run the commands from the repository root after [installation and workspace preparation](../docs/STANDALONE.md#prepare-a-workspace). Use a new output directory for each command. The scripts check the implementation independently of the saved ranks.

## Figure and table checks

Run `python shared/paper.py test report_plots` after installing the Python dependencies. This offline test compares plotted and numerical reports, validates the learner-count points and full-range whiskers, and checks shared map scales and out-of-range colors. It checks normalized components across all 3,168 splitting rows and inspects the plotted bars, missing-capacity marks and MSE whiskers on representative pages.

Run [the export test](../shared/test_exports.py) with `python shared/test_exports.py`. This check requires only the Python dependencies. It runs all 14 entry points and checks OCT markers and scores, BSDS boxplot quartiles and axes, and the individual points, means and across-design MCSEs in S99 and S100. It also recomputes the 192 estimates in S109a and the 128 in S109b from matched losses. Changing the unused 0.3 to 0.5 contrasts must leave every plotted S109b point unchanged.

The test also supplies distributed results in the file layout produced by the design, splitting and frame fits. It starts without the three figure inputs in `synthesis/`, builds the post-fit report and compares those inputs and all 27 numerical CSVs against the offline report. It then exercises all ten spherical export commands. This checks the reporting stage without running the full parameter search. Both Linux and macOS jobs in the [workflow](../.github/workflows/verify.yml) run this test.

For Table S57, the numerical report checks both panels. The [table script](../shared/spherical_tables.py) checks that the full and leave-one-out MSE contrasts agree with the paired losses and that squared bias plus variance equals MSE. The [splitting study](../FigS101_S109b_TableS57/spherical_splits.py) also checks the paired component estimates whenever the study is refitted. See the [aggregation details](../docs/STANDALONE.md#table-s57).

## Splitting rules and four-child reconstruction

For the experiment in Section S10.2.11, start with the simulation workspace.

```sh
python shared/paper.py audit --work ../sim --suite split --output ../split-check
```

Read `../split-check/split/engine_parity.json`. A successful run sets `passed` to true. The file gives errors by method, depth and sample size. The test compares the compiled engine and the Python implementation bundled with the [splitting experiment](../FigS101_S109b_TableS57/). It checks single trees and 20-stage boosting for `adapt`, `balance` and `balance4`. The main spherical comparison uses binary `adapt` splits.

For positive child counts, let D be the diagonal matrix of counts and B the matrix of detail rows. With four occupied children there are three rows. The audit checks B D Bᵀ against the identity, then repeats the check with the normalized constant row included. Adding the detail contributions back to the parent mean must recover the occupied child means. Boundary queries compare child indices directly, including at vertices and on edges, so matching predictions cannot mask an assignment error.

| Quantity | Absolute tolerance | Relative tolerance |
|---|---:|---:|
| Detail and full Gram matrices | 2 × 10⁻¹⁴ | 0 |
| Reconstructed child means | 2 × 10⁻¹³ | 0 |
| Single-tree predictions | 2 × 10⁻¹⁰ | 2 × 10⁻¹⁰ |
| Boosted predictions | 2 × 10⁻⁹ | 2 × 10⁻⁹ |
| Four-way boundary assignments | Exact | Exact |

## Benchmark trees

The [Numba kernels](../benchmark/src/fast_tree.py) and [Python reference](../benchmark/src/reference_models.py) use the same training samples and queries. The wavelet audit needs the full workspace because it uses both C2 and Planck. Run a representative check first. Omit `--ids 0 75` to run all 80 cases.

```sh
python shared/paper.py audit --work ../work --suite wavelet --ids 0 75 --output ../tree-check
python shared/paper.py audit --work ../work --suite streaming --output ../stream-check
```

Inspect `wavelet/summary.json` and `wavelet/results/` under the first output. The full suite includes 56 representative cases across four methods, seven templates and two sample sizes, plus 24 special cases. It compares predictions through learner 100 using absolute and relative tolerances of 10⁻¹⁰. Node means and Haar coefficients use 10⁻¹² absolute and 10⁻¹¹ relative tolerance. The SPCA failure for coincident points on the first coordinate axis is recorded as a shared limitation. The streaming audit checks later scores through 5,000 learners. See `streaming/checks.json` in the second output.

## Spatial and Fréchet checks

```sh
python shared/paper.py audit --work ../sim --suite wahba --output ../spline-check
python shared/paper.py audit --work ../sim --suite krr --output ../kernel-check
python shared/paper.py test audit_inputs --with-r
```

- The [Wahba implementation](../benchmark/src/wahba.py) is checked against R's mgcv kernel and a Legendre expansion. Maximum absolute kernel error must be below 10⁻¹⁰. Maximum prediction error divided by the response standard deviation must be below 10⁻⁷. The constant-response check uses 10⁻⁸.
- The [KRR check](../benchmark/src/krr_kernels.py) compares the intrinsic kernel table with a spectral sum and refined quadrature, using bounds of 1.2 × 10⁻¹¹ and 2 × 10⁻¹⁰, respectively.
- The [Fréchet engine](../benchmark/src/code/scalar_frechet.cpp) is compared with the bundled R implementation of FrechForest 0.95. The tree audit checks bootstrap indices, node membership, split coordinates and random-number states exactly. Its numerical comparison uses an absolute allowance of 10⁻¹² times the response scale plus 10⁻¹⁰ times the absolute reference value for predictions.

## Combined checks

```sh
python shared/paper.py audit --work ../work --suite quick --workers 2 --output ../audit
```

This combines the kernel and splitting checks with selected wavelet, Fréchet and noise-redraw cases. Inspect `../audit/completed.json` and the per-suite results. The separate 13-method replay audit uses its own reference designs. The 14-method rankings come from the main benchmark.

The input status is `exact` when the decoded arrays and fold records match the reference bytes. A status of `numerically_equivalent` identifies permitted roundoff in regenerated simulated coordinates or responses. Add `--exact-inputs` to require byte equality. For the expanded checks, use `--suite all` with a fresh output directory. This includes long ensemble paths and can be computationally expensive.

The [audit source archive](../shared/checks.zip) is expanded automatically. The prepared workspace contains `audits/` and `tools/` with the runnable checks, including `tools/verify_engine.py` for splitting rules.
