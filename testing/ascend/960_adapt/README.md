# Ascend 960 validation bundle

The validation cases and recorded outputs are packaged in
`case_bundle_20261204.tar.gz` (SHA256
`9d4bbc7c96d56a97b871b0bd9ae4317bd6be0455f8786e5b73d8eb50e0073563`).
The archive contains the `case/` directory, including front-end cases, runners,
manifests, generated AscendC sources, results, and exploratory diagnostics. The original 50 cases are documented in `case/validation_report.md`; the five
new sid/dual_copy cases, with full frontend, 950 runtime, and 950/960 CodeGen,
are documented in `case/focused_additions_20261208.md`.
The December 7 case update adds 16 Cube/Vector, sid, multi-block, SimtVF, and Vector(1/2) cases that passed full-output validation on Ascend 950. Four failed candidates remain under `case/exploratory/` and are not part of the formal manifest. Ascend 960 results are CodeGen only.
The December 8 update adds five focused cases to the formal manifest: 55 cases
and 56 scheduling configurations in total. All five pass full-output checks on
Ascend 950 and generate AscendC for 950, 960DT, and 960PR. One failing 950
candidate is preserved as exploratory evidence and excluded from the manifest.
960 hardware execution remains unverified.
Python bytecode, the device lock file, and local build diagnostics are excluded.
The December 7 refresh adds R10–R13 while retaining R06–R09. The new
cases perform multiply and add inside one SIMD VF before row reduction.
All four passed complete-output accuracy checks on Ascend 950; Ascend
960DT/PR results are CodeGen only. The unpacked `case/`
directory is ignored by Git so that rerunning cases does not add generated
files to the working tree.

From this directory:

```bash
sha256sum -c case_bundle_20261204.sha256
tar -xzf case_bundle_20261204.tar.gz
cd case
TILELANG_CASE_REPO="$(git rev-parse --show-toplevel)" python3 run_aiv_formal.py
```

The runtime commands require a built TileLang checkout and an Ascend device.
See `case/README.md` and `case/aiv_formal_validation.md` after extraction for
the numerical and CodeGen commands and the limits of the recorded results.
