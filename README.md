# Encrypted top-p sampling: held-out results reader

This reader reproduces the held-out CKKS **aggregate analysis** from recorded scoring observations. It does not run an encrypted sampler or reproduce the whole study. No model, dataset download, GPU, package installation or network call is needed.

## Run

Use Linux and CPython 3.12. From the root of the extracted reader:

```sh
python3 -I -B replay.py verify
python3 -I -B replay.py replay
python3 -B -m unittest -v test_replay
python3 -I -B replay.py verify
```

The analysis prints a JSON report only after exactly matching the frozen selected aggregate fields. Verification rejects extra files and directories, invalid manifest records, links in reader inputs, and changed bytes. Only an actual root `.git` directory is accepted as checkout metadata; its contents are never inspected. The commands do not modify the reader.

Both CLI actions accept `--manifest-sha256 <trusted-pin>`. Obtain that pin from the reviewed revision or another trusted source. Without it, verification checks consistency, not authenticity. Run only trusted copies of the reader itself.

## What the analysis measures

The real-projection configuration has 30 recorded positions and 960 draws. The uniform-ternary configuration has 10 recorded positions and 320 draws. Each position contributes 32 draws; these configurations are reported separately, not as independent trials of a shared population. The report includes:

- Position completion and the Wilson 95% interval over each configuration's scheduled positions.
- Mask equality with the reference nucleus (`mask_eq_H`), and distances to the reference nucleus and softmax.
- Counts of draws in the reference nucleus (`in_H`), near one-hot draws (`noh`), agreement with the exact draw (`agree`) and draws satisfying both the support and near-one-hot checks (`clean_draws`). These counts use `draws` as denominator. A draw-level interval is not a position-level uncertainty estimate.
- The original three checks: at least 90% positions complete, at least 90% of completed positions within mask TV 0.01, and at least 99% of draws in support and 95% near one-hot. `ACCEPT` concerns those checks on these records, not security or sampler correctness in general.

See [DATA.md](DATA.md) for the projection and omissions, [CONTRIBUTING.md](CONTRIBUTING.md) for validation, and [NOTICE.md](NOTICE.md) for release status.

## License

The reader code uses the MIT license in [LICENSE](LICENSE).
