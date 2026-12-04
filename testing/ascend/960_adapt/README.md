# Ascend 960 validation bundle

The validation cases and recorded outputs are packaged in
`case_bundle_20261204.tar.gz` (SHA256
`3a2315baaf6ffaf35a9c9a75be271c532430160e5058ea84776cc2e911987483`).
The archive contains the `case/` directory, including front-end cases, runners,
manifests, generated AscendC sources, results, and exploratory diagnostics.
Python bytecode and the device lock file are excluded. The unpacked `case/`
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
