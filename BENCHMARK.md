# Controlled benchmarking plan (not executed)

No hardware run, checkpoint download or inference server has been performed by this repository. The commands in README calculate synthetic reference results only.

Before an approved hardware experiment:

1. Record model and quantization revision, exact runtime and build SHA, draft revision if used, OS/driver/CUDA/device identity, available memory, tensor and cache formats, and config digest. Keep private paths and prompts out of public results.
2. Select a fixed public or locally authored safe prompt suite: deterministic short math, summarization of synthetic text, simple JSON and documented long-context retrieval. Preserve tokenizer, template, seed, sampling, output limits and reasoning setting. Do not compare different prompt or quality protocols as equivalent.
3. Measure identical cases after warm-up with repeated cold and warm trials; separate prefill and generation. Record prompt/context/output-token counts, time to first token, inter-token latency distributions, completion throughput, successful output count, peak memory, and errors. Test a small bounded matrix of context and concurrency first; expand only with validated memory headroom. Keep errors in totals.
4. Verify deterministic greedy output parity where applicable; for sampling verify distributions/quality independently. Compare exact machine and runtime revisions before interpreting differences. Record draft/verification work, accepted prefix lengths, rejected work and actual target passes when speculation is enabled.
5. Compare independent CPU reference outputs to GPU kernel output using specified precision, tolerance, layout and rounding. An arithmetic match alone does not establish model quality or runtime safety.
6. Report measured data separately from the synthetic CLI estimates. No claimed acceleration or fit absent reproducible completed trials. If a test is unsupported, label it unverified rather than zero or pass.

Use a separate reviewed runbook for GPU or server operations; the source here intentionally does not include launch, download, remote execution, or publishing scripts.
