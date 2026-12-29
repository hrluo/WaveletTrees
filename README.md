# Wavelet Tree Ensembles for Triangulable Manifolds

Reproduction code for the [paper](https://arxiv.org/abs/2601.20254) by Hengrui Luo, Akira Horiguchi and Li Ma. The folders follow the figure and table numbers in the revised manuscript and supplement. Outputs that use the same fits share a folder.

## Start here

Use Python 3.12 on macOS or Linux. From the repository root, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r shared/requirements.txt
python shared/paper.py verify
python shared/paper.py check
python Table1_2/run.py --output ../main-tables
```

Open `../main-tables/table1.csv` for simulations and `table2.csv` for observed maps. These tables use the included test scores. Choose a new directory for each output. Paths are relative to the directory where you run the command.

## Find a figure or table

Each folder has a `run.py`. For example, from inside `Fig2` run `python run.py --output ../../mesh`. Keep the folders together because they share model code and inputs.

| Paper output | Folder | What it produces |
|---|---|---|
| Figure 1 | [Fig1](Fig1/) | Balanced and unbalanced Haar partitions of the star image, reconstructions and seed checks |
| Figure 2 | [Fig2](Fig2/) | Spherical refinement and four triangular split rules |
| Tables 1–2 | [Table1_2](Table1_2/) | Best-comparator contrasts, ranks, variances and split-level differences |
| Tables S1 and S1a | [TableS1_S1a](TableS1_S1a/) | Descriptive cost bounds and method properties transcribed as CSVs |
| Figures S1–S4a | [FigS1_S4a](FigS1_S4a/) | OCT, BSDS and astronaut image experiments |
| Figures S5–S6 and Tables S2–S3a | [FigS5_S6_TableS2_S3a](FigS5_S6_TableS2_S3a/) | Tree templates, selected learner counts, `mtry` frequencies and first-place counts |
| Figures S7–S92 and Tables S4–S46 | [FigS7_S92_TableS4_S46](FigS7_S92_TableS4_S46/) | 43 paired plots and LaTeX tables, with an index by setting. Refitting split 0 adds sphere maps. |
| Tables S47–S48 | [TableS47_S48](TableS47_S48/) | KRR kernel sensitivity |
| Figures S93–S100 and Tables S49–S56 | [FigS93_S100_TableS49_S56](FigS93_S100_TableS49_S56/) | Bias, variance, MSE and response-noise sensitivity |
| Figure S93a | [FigS93a](FigS93a/) | Shared first tree for B3. Use `--fit shared` for the stage-wise figure. |
| Tables S49a–c and S56a–c | [TableS49abc_S56abc](TableS49abc_S56abc/) | Regional prediction, edge contrasts and win counts |
| Figures S101–S109b and Table S57 | [FigS101_S109b_TableS57](FigS101_S109b_TableS57/) | Splitting rules, bias–variance curves and changes with noise |
| Tables S58–S59 | [TableS58_S59](TableS58_S59/) | Fréchet boosting with three candidate coordinates |
| Figure S110 and Tables S60–S66 | [FigS110_TableS60_S66](FigS110_TableS60_S66/) | Galactic coordinate frames, tilts and latitude bands |

### Rebuild from saved scores

The first two commands draw illustrations. To generate several numerical outputs efficiently, build the report once and reuse it with `--report`.

```sh
python Fig1/run.py --output ../star
python Fig2/run.py --output ../mesh
python shared/paper.py report --output ../report
python FigS1_S4a/run.py --report ../report --output ../image-summary
python FigS7_S92_TableS4_S46/run.py --report ../report --output ../settings
python FigS101_S109b_TableS57/run.py --report ../report --output ../splits
```

The report works offline after installation. It recomputes rankings, contrasts and uncertainty from stored scores and uses supplied component summaries where prediction arrays are needed. It checks all 26 later numerical tables. The plotting scripts reproduce the comparisons in the paper. Layouts and illustrations can differ from the typeset panels. The S3 images, first-split sphere maps and stage-wise S93a plot require the inputs or fits described below.

For each setting, ranks order 14 mean test MSEs over 20 matched replications or splits. A positive comparator-minus-RR-Boost difference favors RR Boost. The paired MCSE is the sample SD of the 20 differences divided by √20. Tables 1–2 scale the mean and MCSE by 1,000 divided by the signal or observed-map variance.

## Fit models

Use R 4.5 with a C++ compiler. The tested R versions are in [renv.lock](shared/renv.lock). With R 4.5.2, restore the dependencies into a new library.

```sh
export R_LIBS_USER="$PWD/../wavelet-R"
mkdir "$R_LIBS_USER"
Rscript --vanilla -e 'install.packages("renv", lib=Sys.getenv("R_LIBS_USER"), repos="https://cloud.r-project.org")'
Rscript --vanilla -e 'renv::restore(project="shared", library=Sys.getenv("R_LIBS_USER"), prompt=FALSE)'
```

Keep the library variable set in subsequent shells. A simulation-only workspace includes the 540 simulated designs and the image tools. The following installation check fits all 14 methods with a reduced grid.

```sh
python shared/paper.py prepare --simulations-only --output ../sim
python FigS7_S92_TableS4_S46/run.py --fit benchmark --work ../sim --cases A1_noise0.1 --replicate 0 --smoke --output ../small
python FigS93a/run.py --fit shared --work ../sim --output ../shared-tree
```

Inspect `../small/output/sphere_comparisons.pdf`. Omit `--smoke` to use the paper's grid. Choose comma-separated case IDs and zero-based replications or use `--replicate all`. The benchmark can resume an interrupted run with `python ../sim/benchmark/run_benchmarks.py --resume --output ../small`.

### All spherical studies

Five processed maps are included. The first command fetches the three remaining maps (about 2.08 GB). To use local provider files, add `--source-dir /path/to/files`. Acquired inputs are kept in `.local-data` or the directory named by `WAVELET_DATA`.

```sh
python shared/paper.py acquire maps
python shared/paper.py prepare --output ../work
python shared/paper.py fit --family all --work ../work --workers 2 --output ../fresh
```

This is a large computation. The main benchmark alone requires 12,040 tuned evaluations, including four boosting methods searching 1–5,000 learners. The combined run passes new selections to dependent analyses. Separate runs can use the saved controls. For example, `python TableS47_S48/run.py --fit krr --work ../work --output ../kernels` refits the kernel study. The other study names are `benchmark`, `designs`, `spatial`, `shared`, `fixed1`, `splits`, `fixed3` and `frames`. See each folder's `--help`. To match a GISS source file, use `python shared/paper.py check --giss-source /path/to/gistemp1200_GHCNv4_ERSSTv5.nc` with the 9 June 2024 version.

### Image studies

The astronaut example uses bundled data. Try `python FigS1_S4a/run.py S4a --quick --output ../astronaut`. Omit `--quick` for the full sweep.

For S1–S4, read the [data terms](#data-sources-and-terms) and use the confirmation flag only if your use is permitted. Build WARP in the prepared workspace, then obtain just the data needed for your figure.

```sh
python ../sim/tools/install_warp.py --work ../warp-build --library ../warp-library
export R_LIBS="$PWD/../warp-library"
python shared/paper.py acquire oct bsds --accept-research-terms
python FigS1_S4a/run.py S1 --list
python FigS1_S4a/run.py S2 --image 100075 --noise 0.2 --method TI --output ../example
```

Use `python FigS1_S4a/run.py S1 --output ../oct` for the 180 OCT fits. Substitute S2, S3 or S4 and a new output directory for the BSDS studies. S2 runs 16,368 fits. S4 runs 1,198 fits and uses 598 complete pairs. Fresh BSDS fits share seeded noise within each condition. Some published noise fields and random states are unavailable, so new scores can differ.

For S3, the included scores give the four caption values. To verify the six displayed panels and refit on the displayed noisy images, supply the matching supplement PDF after obtaining BSDS.

```sh
python shared/paper.py acquire s3 --supplement /path/to/sinica_R1_v1_supp.pdf --accept-research-terms
python shared/paper.py check
python FigS1_S4a/run.py S3 --published-input --output ../s3
```

## Shared code and checks

[Shared routines](shared/) supply the [spherical models](shared/models/), [study launcher](shared/paper.py) and [data acquisition code](shared/data/acquire.py). [The path index](shared/paths.json) tells the launcher how to stage a temporary working copy. Use the folder entry points. There is no manual unpacking step.

- `shared/inputs.zip` holds designs, scores, templates, configuration files and the two third-party source packages. `shared/checks.zip` holds test and audit sources and the separate 13-method audit inputs. The splitting folder's `protocols.zip` preserves the source snapshots checked by its study manifest.
- [SHA-256 checksums](shared/SHA256SUMS) cover the public files. `verify` checks the complete inventory. `check` validates saved results. `python shared/paper.py test report_plots` compares both report modes. The [workflow](.github/workflows/verify.yml) also tests image and spherical fits, Fréchet predictions and recovery on Linux and macOS.
- Run `python shared/paper.py audit --work ../work --suite quick --output ../audit` for implementation checks. Use `--suite signals` for normalization checks and `--suite redraws` for the 10,800 response redraws. The 13-method audit uses separate designs and does not determine the benchmark ranks.

## Data sources and terms

The data retain their providers’ terms. Cite the products used. The public package excludes the Planck, IRIS and Haslam response arrays, Duke OCT images, Berkeley photos and S3 panels.

<details>
<summary>Maps, images and acknowledgments</summary>

**Galactic maps**

The external FITS inputs are converted to nested HEALPix order. The program averages valid equal-area children in each parent cell, requires at least 99% coverage and converts the Planck I_STOKES column from K to mK. The maps use Galactic coordinates on an equal-area HEALPix grid with NSIDE 32 and 12,288 cell centers.

- [Planck PR3](https://www.ipac.caltech.edu/doi/10.26131/IRSA558) supplies the 353 GHz full-sky HFI intensity map.
- [IRIS](https://lambda.gsfc.nasa.gov/product/iras/iras_iris_info.html) supplies the 100 µm coadded map `IRIS_nohole_4_1024.fits`.
- [Haslam](https://lambda.gsfc.nasa.gov/product/foreground/fg_2014_haslam_408_info.html) uses the 408 MHz map reprocessed by Remazeilles and colleagues, with sources and stripes removed and no artificial small-scale fluctuations.
- [HI4PI](https://lambda.gsfc.nasa.gov/product/foreground/fg_hi4pi_info.html) permits scientific and educational publication and reproduction. This archive includes the aggregated map for those purposes. Cite the [HI4PI Collaboration (2016)](https://doi.org/10.1051/0004-6361/201629178) and use the provider’s requested acknowledgment. The Parkes telescope is part of the Australian government-funded ATNF managed by CSIRO. EBHIS observations used the 100-m MPIfR telescope at Effelsberg with DFG support under KE757/7-1 through 7-3. Acknowledge NASA HEASARC’s [LAMBDA service](https://lambda.gsfc.nasa.gov/contact/index.html).

**Earth data**

- [ETOPO 2022](https://www.ncei.noaa.gov/products/etopo-global-relief-model) uses the 60-arc-second ice-surface relief grid in metres, including bathymetry. Latitude-edge area weights give 12,288 NSIDE 32 cells with at least 99% valid coverage.
- [VIIRS](https://doi.org/10.6084/m9.figshare.22262545.v8) uses measured radiance at NSIDE 64, 60°S–70°N, retaining 12,505 cells with at least 50% land and 99% valid land coverage.
- This product was made utilizing 2023 Annual VNL V2 data produced by the Earth Observation Group, Payne Institute for Public Policy, Colorado School of Mines. The [EOG terms](https://eogdata.mines.edu/files/EOG_products_CC_License.pdf) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We masked and area-averaged the measured radiance. See [Elvidge et al. (2021)](https://doi.org/10.1080/01431161.2020.1810949). The land mask is from [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/).
- [IMERG](https://erddap.aoml.noaa.gov/hdb/erddap/info/precipitation_2023/index.html) uses all 48 half-hour rates on 15 July 2023 UTC. The source headers identify Early Run V06D despite the archive’s Final label. Half-hour integration gives mm/day. Area-weighted aggregation at NSIDE 32 between 60°S and 60°N retains 10,598 cells with at least 99% valid coverage in every interval. Zero precipitation is valid.
- [NASA GISS GISTEMP v4](https://data.giss.nasa.gov/gistemp/index_v4.html) uses 9,707 sampled locations with 2023 annual temperature anomalies relative to 1951–1980. The source is the 9 June 2024 version of `gistemp1200_GHCNv4_ERSSTv5.nc`. HEALPix defines spatial blocks. Response variances give equal weight to sampled locations.
- The United States government map inputs are attributed to NASA GISS, NASA GPM and NOAA NCEI. See the [NASA data guidance](https://forum.earthdata.nasa.gov/viewtopic.php?t=6540), [GPM data policy](https://gpm.nasa.gov/data/policy), and [NOAA relief data FAQ](https://www.ngdc.noaa.gov/mgg/global/dem_faq.html). No provider endorsement is implied.

**Images**

- **OCT.** See [Duke VIP Lab](https://people.duke.edu/~sf59/fang_tmi_2013.htm) and cite Fang et al. (2013). The site describes academic-research use of the software and requests attribution for data use. The downloader reads only 1.tif and average.tif in the 18 folders under “For synthetic experiments”. It never executes MATLAB code. The source pairs are 900 × 450 except pair 9, which is 900 × 401. Bicubic resizing to 1,024 × 512 reproduces the 36 grayscale arrays used in the experiment.
- **BSDS.** The [Berkeley terms](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) describe noncommercial research and education. Follow the provider’s citation and results-sharing requests and cite Martin et al. (2001). The tool reads only the 200 training JPEGs from [the authors’ pinned training folder](https://github.com/hrluo/WaveletTrees/tree/26a5b2eac7674ea6939232fee2f30d6e3358dcb4/Fig6_7_8/train_noiseless). Starting with these processed inputs preserves the study’s precise grayscale conversion, resize and JPEG encoding. This release does not redistribute the photos.
- The astronaut arrays derive from the [NASA photograph of Eileen Collins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), identified there as public domain. The image is used as a numerical illustration.

</details>

## Citation and software rights

See [CITATION.cff](CITATION.cff) and [LICENSE](LICENSE). The authors reserve rights in their original contributions. Third-party terms apply to the following components.

- Wavelet trees build on the [authors’ implementation](https://github.com/hrluo/WaveletTrees/tree/26a5b2eac7674ea6939232fee2f30d6e3358dcb4).
- [FrechForest 0.95](https://github.com/Lcapitaine/FrechForest/tree/fa98224fbd35b978371cdeeb5770172a53b4f372), by Louis Capitaine and contributors, the [scalar-response adaptation](shared/models/scalar_frechet.cpp) and the Fréchet audit sources in `shared/checks.zip` retain [GPL-2](shared/LICENSES/GPL-2). The source headers document dated changes to coordinate selection, scalar responses and diagnostic recording.
- [SHAH](FigS1_S4a/shah.R), copyright 2014 Piotr Fryzlewicz, accompanies the work of Fryzlewicz and Timmermans and is licensed under [GPL-3 or later](shared/LICENSES/GPL-3).
- [WARP 1.0](https://github.com/dcbdan/WARP/tree/0386df5720ab24bf8569e92ed60a5008f15ed103), copyright 2017 Meng Li and Daniel Bourgeois, retains its [MIT license](shared/LICENSES/WARP-MIT.txt). The WARP and FrechForest source archives are in `shared/inputs.zip` under `vendor/`.

## AI disclosure

The authors used generative AI tools (GPT 5.6Sol/6.3 Astra) to assist with development of the computational and visualization code, and organization and testing of this repository. The authors take responsibility for the work.

