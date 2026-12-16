# Experimental baseline

For future profiling, simulator accuracy tests, and performance experiments in
this project, use the PR implementation with execution fingerprints and the
physical-row padding policy together.

- Set `DOOLY_EXECUTION_FINGERPRINT=1` before tracing and retain it through
  resolution/profiling. Verify execution evidence is present; an environment
  flag alone does not make legacy profiles fingerprinted.
- Use `doolysim.core.padding_policy.PaddingAwarePredictor` with capture sizes
  from the actual deployment, verified operation keys, and dispatcher-derived
  graph eligibility. For logging/breakdowns, pass the same policy-generated
  `execution_rows` to the underlying API. Do not guess buckets or apply dense
  padding to attention, request counts, or collectives.
- Record the Git commit, flags, capture sizes, selected operations, eligibility,
  scheduler state and physical rows with experiment results. Reject missing
  required execution evidence and invalid cache coverage.
- Feature-off and unpadded cases are permitted as explicitly labeled regression
  controls. Historical results remain historical; rerun calibration before
  applying a residual model trained on the unpadded baseline.
- CPU unit tests may use synthetic records to test these contracts. GPU runtime
  validation requires the actual deployment and its execution probes.

See `docs/simulator-padding.md` for the validated scope and usage.
