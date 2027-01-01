# Contributor instructions

- This is an original source-only CPU reference research project. Do not describe it as a native CUDA inference engine or a measured performance result.
- Work offline by default. Do not download weights, contact model servers, probe hardware, install external model/runtime packages or start GPU jobs in CI or tests. The separate Gitleaks CI job may retrieve its checksum-pinned security scanner. Keep real checkpoints, client configuration, private prompts, credentials, and benchmark results out of Git.
- Preserve explicit assumptions and units. Aggregate format accounting is not actual checkpoint or device allocation. Distinguish upstream architecture facts from synthetic examples, and cite authoritative upstream references.
- Run `python3 .github/check_source.py` and `python3 -m unittest discover -s tests -v` for each change. Tests must use synthetic local input. Keep subprocess output and logs free of credentials. The full committed-source Gitleaks job applies default rules with no suppressions; the lightweight local checker is not a substitute.
- Do not add a license on behalf of an upstream model or reinterpret its terms. Confirm license, model and draft revision before any later approved runtime experiment. Do not silently treat unsupported hardware/runtime as supported.
- Never merge a failed check; maintain read-only default CI permissions and pinned actions.
