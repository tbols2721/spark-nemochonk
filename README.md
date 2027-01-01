# Spark NemoChonk

Experimental native-inference research foundation for Mistral NemoChonk Nano 95B A7B Preview, comparing an MXFP4 MTP baseline and an MXFP4 target with an external DFlash-2 drafter. **CPU-only numerical and synthetic planning tools today; not a GPU engine or a runtime integration.** No weights, private profiles, server scripts or measured results are distributed.

## Model-specific architecture

[Mistral's official model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) describes Mistral 5 Nano Preview as a mixture-of-experts model with approximately 95.2B total and 6.7B active parameters, 72 sublayers, 512 routed experts with top-10 selection plus a shared expert, MTP, and hybrid GDP attention. Active parameter count does not measure resident model bytes. The hybrid contains state and sparse attention; a dense-transformer KV formula is not a verified memory model for it.

The existing [local-llm-lab](https://github.com/tbols2721/local-llm-lab) profiles `nemochonk-nano-95b-a7b-preview` and `nemochonk-nano-dflash2` are public **client examples only**. Their custom server builds were not distributed, and neither server is launched, copied or contacted here. The model card verifies native MTP; it does not establish a specific compatible external DFlash-2 draft for these examples. The [DFlash-2 authors' description](https://inco.ai/blog/dflash2/) explains a parallel draft and target verification; a compatible checkpoint and license must be established before implementation.

| Variant | Research focus |
|---|---|
| MXFP4 + MTP | E2M1 / E8M0 block decode and dot oracle, all-resident MoE payload estimate, explicit cache/state assumptions, toy greedy verification |
| MXFP4 + DFlash-2 | Same target storage model plus explicitly reserved external drafter bytes, conditional prefix acceptance scenario, verify correctness before measuring speed |

## Run offline (Python 3.11+ standard library)

```sh
python3 -m unittest discover -s tests -v
python3 .github/check_source.py
python3 -m spark_nemochonk plan --variant mxfp4-mtp --context 32768 --mxfp4-params 90000000000 --bf16-params 5200000000 --kv-bytes-per-token 1024 --fixed-state-bytes-per-sequence 1048576
python3 -m spark_nemochonk plan --variant mxfp4-dflash2 --context 32768 --mxfp4-params 90000000000 --bf16-params 5200000000 --kv-bytes-per-token 1024 --fixed-state-bytes-per-sequence 1048576 --external-draft-bytes 2147483648
python3 -m spark_nemochonk mxfp4-block 21212121212121212121212121212121 127
python3 -m spark_nemochonk verify --proposal 5,7,9 --target 5,8,1,2
python3 -m spark_nemochonk expected-round --probabilities 0.8,0.7,0.5 --draft-ms 1 --verify-ms 2 --baseline-token-ms 3
python3 -m spark_nemochonk route --scores 0.4,0.8,0.8,0.1 --top-k 2
```

All byte counts, parameter partitions, cache coefficients, costs and probabilities supplied here are **synthetic scenarios**, not actual NemoChonk checkpoint sizes, resident memory, GPU timings or acceptance rates. Default budget is 128 GiB only as an arithmetic scenario.

## Accounting and oracle limits

- OCP MXFP4 uses 32 E2M1 values and one E8M0 scale: a conceptual 16 packed bytes plus one scale byte per block. Payload uses aggregate block rounding and BF16 remainder × two bytes. This omits per-tensor/row alignment, packaging, extra heads, vision buffers and allocator overhead. Include all resident experts in target partition; the active parameter count must not be substituted for resident parameters. Include any MTP weights in the target partition rather than silently omitting them.
- Cache/state coefficients are mandatory user-specified assumptions: `sequences × (context × kv_bytes_per_token + fixed_state_bytes_per_sequence)`. Sparse or recurrent designs need layout-specific estimates; this simplified scenario does not claim their actual scaling. DFlash-2 requires a positive explicit external draft reservation that includes any hypothesized draft weights/state. The MTP baseline rejects an external draft reservation.
- The MXFP4 oracle uses a linear code layout, lower nibble first, unsigned exponential scale `2^(code−127)`; 255 is rejected as NaN. The dot routine is Python/float64, not actual kernel accumulation or GGUF parsing.
- The greedy verifier emits the matching proposal prefix and one target correction/bonus token; `target` is an explicitly supplied conditional verifier token list of length proposal+1. It is a toy oracle, not an implementation of the learned MTP head, DFlash-2 parallel attention or stochastic acceptance. Conditional prefix probabilities `p_i` give expected accepted count `Σ_i Π_{j≤i} p_j`; the cost scenario assumes one correction/bonus per round and fixed supplied costs. Its ratio is hypothetical, not measured speed. The synthetic top-k stable tie rule is not the model router.

## Roadmap

1. Pin target artifact, format and architecture revision; determine exact model and draft license/compatible target revision. Document original tensor layouts, sparse and recurrent state; treat unsupported configurations as unverified.
2. Create bounded metadata-only inspection and validate MXFP4 packing, expert routing/state and memory accounting on synthetic fixtures. No real weights in repository or CI.
3. Add native C/CUDA CPU/GPU differential microkernels for explicitly approved ARM64/GB10 experiments; measure actual memory headroom before attempting long-context runs.
4. Integrate MTP as a baseline, then a separately licensed compatible DFlash-2 draft. Verify target-token parity and correction semantics before measuring controlled [benchmark cases](BENCHMARK.md). No inference or speculation runtime has been implemented here.

## Provenance and terms

The [official NemoChonk model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) identifies the **Mistral 5 Ecosystem Open-Weight License**, not standard MIT; its conditions and separate agreement requirements must be reviewed for deployment. The repository does not redistribute its weights or declare terms for third-party drafts. The [OCP MX specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/#page=10) and [E8M0 definition](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/#page=14) supply the format reference, and the [DFlash-2 authors](https://inco.ai/blog/dflash2/) describe the algorithm. The original reference code here does not copy those artifacts; no repository-wide license grant is made in this initial candidate. No affiliation with Mistral, Inco AI or NVIDIA is claimed.
