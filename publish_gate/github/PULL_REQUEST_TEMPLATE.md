# Pull request

## Summary

<!-- What changed, and why? Link the issue or design note. -->

## Type of change

- [ ] Bug fix
- [ ] Compiler / ISA change
- [ ] Runtime / driver change
- [ ] RTL change
- [ ] Documentation / benchmark / tooling
- [ ] Release or CI change

## Validation

Commands run and results:

```text
# Example:
# make build
# make -C runtime test
# python -B -m unittest discover -s tests -t .
# make -C rtl/sim lint smoke
```

- [ ] Relevant unit/integration/release tests pass.
- [ ] RTL lint/smoke passes when RTL changed.
- [ ] `./publish_gate/prepublish_gate.sh . --require-prototypes` passes (when
      the ISA v0.1 prototype directories are present).
- [ ] Documentation and leaderboard/receipt claims remain consistent.

## Hardware and toolchain

- Board / bitstream:
- Host OS / architecture:
- Python / compiler / Verilator versions:
- Reproducibility notes:

## License and provenance

- [ ] New files carry an SPDX identifier and copyright notice, or the directory
      has a LICENSE file.
- [ ] No AGPL code or AGPL-licensed weights are added; external-evaluation-only
      material remains outside this repository.
- [ ] Third-party code, data, or weights are documented in
      `docs/third_party_licenses.md`.
- [ ] I did not modify `release/`, `rtl/`, or `benchmarks/receipts/` unless this
      PR is explicitly a coordinated release change.

## Safety

- [ ] No secrets, tokens, private keys, `.env` files, or personal paths.
- [ ] No build artifacts, waveforms, `obj_dir/`, caches, or large binaries.
- [ ] No unrelated formatting or generated-file churn.
- [ ] I have the right to submit this contribution under the project license.

## Related issues

Closes #
