# Pipeline, architecture and maintenance guide

## Scope and architecture

Spark NemoChonk. First-party CPU-only reference under `spark_nemochonk/` for a possible MXFP4 MTP baseline and hypothetical DFlash-2 external drafter. It decodes E2M1/E8M0 linear synthetic blocks, models all-resident weights and explicit cache/state costs, implements toy greedy target verification and expected accepted-prefix scenario, plus a synthetic top-k selector. [BENCHMARK.md](BENCHMARK.md) is a future comparison protocol, not evidence of draft compatibility or actual throughput.

Independent research, not a delivered inference engine. Read [README.md](README.md) and [AGENTS.md](AGENTS.md). Configuration reviewed 2027-01-01 at [6b98c5a9e7fc](https://github.com/tbols2721/spark-nemochonk/tree/6b98c5a9e7fcd47ba274185c39b6353c5fc1ae5c). Preserve source/terms and explicit distinction between arithmetic, synthetic correctness and measured hardware evidence.

## Current CI

[CPU reference integrity](.github/workflows/ci.yml) runs on pull requests, pushes to main and manual workflow dispatch. `reference` (Ubuntu 24.04, 5 min) pinned checkout with no credential retention, tracked-source/credential-pattern check and CPU unit tests. `Full tracked-source Gitleaks scan` (job ID `secret-scan`, Ubuntu 24.04, 5 min) separate pinned checkout, redacted snapshot scan.

Default permissions are `contents: read`; Actions are pinned to complete SHAs. No publisher, GPU runner, deploy or model download job exists. Manual dispatch only repeats offline checks. No custom secret is referenced; the built-in checkout token is short-lived and not persisted. Do not configure PATs, model API keys or credentials for this pipeline.

## Local verification

Python 3.11+ standard library, Git and Bash; local CPU reference requires no package manager or network. Use an isolated source checkout. The Gitleaks step separately needs Bash, curl, tar, SHA-256 tooling and access to its public tool release. Run the existing CPU-only commands on synthetic data:

```sh
python3 .github/check_source.py
python3 -m unittest discover -s tests -v
python3 -m spark_nemochonk plan --variant mxfp4-mtp --context 32768 --mxfp4-params 90000000000 --bf16-params 5200000000 --kv-bytes-per-token 1024 --fixed-state-bytes-per-sequence 1048576
python3 -m spark_nemochonk verify --proposal 5,7,9 --target 5,8,1,2
python3 -m spark_nemochonk expected-round --probabilities 0.8,0.7,0.5 --draft-ms 1 --verify-ms 2 --baseline-token-ms 3
git diff --check
```

Synthetic tests exercise MXFP4 block decode, E8M0 special code rejection, hypothetical cost/size and draft reservation constraints, target-token prefix/correction behavior and CLI. The toy verifier and router are not learned MTP, DFlash-2 attention, stochastic acceptance or actual runtime. No incompatible models, drafts or prompts are fetched or processed.

## Security checks and trust boundaries

The bounded checker self-tests credential and URL signatures, permits only reviewed root files/source directories and text suffixes, rejects unsafe/symlink paths or source over 256 KiB, parses Python AST, reports type/filename but withholds value. New docs must be exact allowlist entries; no broader suppression. Not a comprehensive scanner.

The separate inline scanner step in `.github/workflows/ci.yml` downloads Gitleaks 8.30.1 over HTTPS, verifies its pinned archive SHA-256, uses default rules with no repository allow/inline suppressions and scans a clean committed snapshot with 100% redaction. It does not scan ignored data, local environments or complete Git history. Stop on acquisition, integrity or scanner error. Do not expose matched values, copy private files, or relax the exact source boundary. There is no third-party Python dependency graph in this milestone, and no dedicated CodeQL, package-advisory or OS vulnerability scan is configured.

No credentials, host identifiers, real prompts, user configurations, logs, model weights, checkpoints or compiled runtime binaries belong in Git, tests or CI artifacts. Do not inspect real model files, caches or local GPU state when documenting or testing this project. Rotate or revoke a confirmed leaked token and review historical exposure separately. Upstream artifacts and licenses are external; a source URL/model card or public project does not grant redistribution rights. Preserve origin citations and current independent-source license posture.

## Numerical limits and staged future work

Weights include all modeled resident experts, not only active experts. Cache/state assumptions are user-supplied logical coefficients, not verified hybrid GDP memory layout. External drafter byte reserve and expected-prefix timings are hypothetical; no compatible draft checkpoint is established. Existing local-llm-lab entries are client-only examples. Preserve Mistral 5 Ecosystem Open-Weight License reference (not standard MIT) and separate review of draft compatibility/rights.

Before any separately approved actual model experiment, review exact model/tokenizer/config/runtime revisions and license, model-supplied code risk, bounded metadata-first loading, actual numerical tolerance and small CPU oracle agreement. Plan explicit resource limits and abort conditions. Match actual tokens, precision and context to a separately reviewed baseline; report failures, measured memory, sample count and uncertainty rather than predicted or selected best-case results. Do not execute that work via this routine documentation/test pipeline.

## Change control, release and rollback

Active main rules require pull requests with resolved review threads, up-to-date successful status contexts `reference`, `Full tracked-source Gitleaks scan`, and no bypass actors; required approval count is zero, independent review remains project practice. Default-branch deletion/non-fast-forward and version-tag updates/deletion are blocked. Use normal reviewed PRs, not administrative bypass or forced changes.

Main merge publishes source only. No build artifact, model package, registry, benchmark or endpoint is released or deployed. Verify exact head and main checks. Do not update tags, overwrite an asset or mint a release for a documentation-only change. Future GPU or model runtime deployment is separate work requiring explicit approval; no built runtime can be rolled back by this pipeline.

If a bounded source gate, test or scanner fails, inspect exact job and redacted output, fix the underlying source or numerical issue, and rerun. Preserve original source and exact reviewed provenance. Revert changes through a reviewed PR rather than retagging or rewriting history. Keep synthetic plan results separate from operating device evidence and preserve user local data.
