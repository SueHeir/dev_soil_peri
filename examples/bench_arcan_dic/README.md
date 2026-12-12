# Arcan mixed-mode DIC: offline compatibility audit

**Not a scientific validation.** This harness extracts three stress-intensity
series and their companion vectors. It does not infer a crack trajectory,
speed, initiation time or growth law. The offline check used only the supplied Mode1
file. No Mode2 measurements or compatible solver prediction were tested.

## Inputs and provenance

Koko et al., [Zenodo record 11098154](https://doi.org/10.5281/zenodo.11098154),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution, file
identity and plotting rules below come from the assignment, not a fresh
inspection of the archive. No raw data are redistributed.

* Mode1, 6 mm, MATLAB v5: MD5 **5e0378302537bae5cd9908fad1fd7c26**.
  SHA-256: `2a94dacd2b0229c7c01bea72362af9f16911aba44cadc723ee0a66ca3741b808`.
  MD5 checks file identity, not authenticity.
* In the supplied plotting instructions, `MakePlots.m` line 12 applies
  `meanRange=meanRange/2.5` before indexing. Thus Mode1 uses MATLAB
  `10:56` inclusive (Python `[9:56]`, 47 samples) and Mode2 uses MATLAB
  `54:82` inclusive (Python `[53:82]`, 29 samples). Indices are dimensionless, not elapsed time. Keep nKI signed;
  take magnitudes of nKII and nKIII. Preserve nKIv, nKIIv and nKIIIv
  unchanged at the same indices. These are the transformations to disclose
  when reusing the data.
* Mode2 file identity, thickness and checksum are not established here.
  Only use the Mode2 comparison for an independently confirmed 6 mm case.
  An operator-supplied digest is not an archive verification by this project.

## Offline use from repository root

Python 3.10+ standard library only. Tests use synthetic in-memory bytes, not
measurements. The CLI prints JSON to stdout; errors exit nonzero.

```sh
python3 -B -m unittest discover -s examples/bench_arcan_dic -p test_arcan.py -v
python3 -B examples/bench_arcan_dic/arcan.py target/mode1.mat
python3 -B examples/bench_arcan_dic/arcan.py target/mode1.mat --candidate /local/prediction.json
python3 -B examples/bench_arcan_dic/arcan.py /local/Mode2-6mm.mat --mode Mode2 --mode2-md5 "$INDEPENDENT_MODE2_MD5"
```

The supplied `target/mode1.mat` has 66 samples per vector. In the JSON
`reference`, indices 10 and 56 give nKI 1.1661 → 1.3689, nKII 0.1521 →
0.9126 and nKIII 0.0507 → 1.4196 (rounded to four decimals). These are
extraction checks, not physical acceptance thresholds. The `/local/` paths
are placeholders.

The reader assumes six top-level real single/double
row or column vectors of equal length, finite throughout. It accepts plain
or zlib-compressed v5 matrices, not nested fields, tables or HDF5. File and
total inflated payload limits are each 128 MiB. Unrelated variables are
not interpreted. If the actual layout differs, stop and review it rather
than flattening, dropping samples or guessing aliases.

A candidate is a JSON object with geometry = "Arcan", thickness_mm = 6,
mode = "Mode1" or "Mode2", units = "source-nK", and four flat arrays:
index (exact ascending MATLAB integers for that window), nKI, nKII, nKIII.
Supply one finite number per component per index, already aligned. Metadata
are operator declarations, not proof of equivalent geometry or loading.
For each component, subtract the transformed reference from the identically
transformed prediction. Report sqrt(sum(error²)/sample count) and max
absolute error in the original nK scale. No fitting, weighting, interpolation
or pass band. Magnitude errors cannot detect shear polarity reversals.

## Compatibility and evidence gaps

The [bond-based plate](../bb_plate_fracture/README.md) measures mode-I
crack extension and speed; the [state-based plate](../st_plate_fracture/README.md)
checks tip advance, damage and energy. Neither establishes matched Arcan
fixture loading or three aligned intensity components. Both geometry labels
are rejected as negative controls even with correctly sized vectors. Existing
thresholds and failures remain independent and unchanged.

The 6 mm designation is treated as thickness pending confirmation. The nK
normalization and physical units are unverified: source-nK means exactly the
stored scale, not an assertion of dimensionless values or MPa√m. Verify the
v fields' definition, units and uncertainty coverage before treating them as
error bars. No uncertainty propagation or statistical significance is claimed.

Before scientific comparison, verify the original script and file schema,
specimen dimensions, notch and material, fixture angle, load/index mapping,
DIC calibration, coordinate conventions, intensity extraction and uncertainty
budget against an independent solver export. No calibration performed.
Prospectively reserve Mode1 for setup/calibration and Mode2 as untouched
holdout; freeze parameters and review criteria before examining holdout
values. Synthetic tests establish software behavior only.
