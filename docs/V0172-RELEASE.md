# L0xRE v0.1.7.2

All six archives are packaged and verified. The corrected Qwen profile has GPU performance qualification on Linux sm89.

A patch release for v0.1.7.1. It fixes Qwen speculative decoding on RTX 30 and 40 series cards ([#42](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/42)) and a Qwen error on greedy requests on every GPU. Inkling is unchanged.

## What's fixed

- **Qwen crash on RTX 30/40 cards (sm86, sm89).** A Qwen request could abort the server with an assertion in `gdn-compact.cuh`. The unified runtime only allowed in-place GDN verification on sm120, even though the kernel it runs supports sm86 and sm89, as it did in v0.1.6.5. The check now accepts all three, so 30/40 series cards use the in-place path again. v0.1.7 and v0.1.7.1 turned in-place GDN off on Linux sm89 only; that workaround is removed.
- **Qwen "resident tree commit failed" on greedy requests (all GPUs).** With `temperature: 0`, every second Qwen request could return HTTP 500. Requests at the profile's default sampling already used linear rejection verification, as v0.1.6.5 perf4 did, and were not affected. The Qwen profile now uses linear verification for greedy requests too (`L0XRE_TREE_VERIFY=0`). Speculative decoding stays on; only the tree-shaped verify, which was failing, is skipped.
- **Qwen deep-context throughput.** The unified Qwen profile now enables the D-LSA attention graph when loading its sparse map. Earlier 0.1.7 builds allocated sparse KV state but used dense attention for Qwen.

Thanks to faternal-hue for the detailed report and workaround in #42.

## Update

Existing installs: `update.cmd` (Windows) or `bash install-l0xre.sh --update` (Linux). Your profile, models and settings are kept. If you added `L0XRE_TREE_VERIFY=0` / `L0XRE_GDN_INPLACE=0` to your launcher as a workaround, remove them.

New installs: see the [v0.1.7.1 release notes](V0171-RELEASE.md#install) or the [quickstart](V0171-QUICKSTART.md).

## Testing

The six archives use runtime binaries from `648ca4d` and the corrected Qwen profile. All six were extracted for checksum and loader verification. The paired RTX 4090 performance run used the standard launcher with the same profile and binaries.

Offline upgrades and rollbacks passed on Linux and native Windows. The installers preserved the selected GPU, Qwen profile, model directory, vision setting, and port.

The packaged Linux sm89 archive also passed 10 alternating greedy and sampled requests and a 68,026-token Qwen smoke test on the RTX 4090.

| Target | Result |
| --- | --- |
| Linux sm120 (RTX 5090, WSL2) | **Build verified** with the corrected Qwen profile. The initial v0.1.7.2 runtime passed the Qwen crash and greedy checks and the Inkling chat, tool, vision, and long-input smoke tests. |
| Windows sm120 (RTX 5090, native) | **Build verified** with the corrected Qwen profile. The initial v0.1.7.2 runtime passed the Qwen installer, greedy, long-input, and vision smoke tests. |
| Linux sm89 (RTX 4090) | **Qwen** passed 10/10 alternating greedy and sampled requests. Compared with v0.1.6.5, the corrected profile cleared the 2% slowdown limit on the paired workloads below. **Inkling** retrieved the expected value in raw completion at 20K, 112K, and 313K with both builds. Prefill was within 1% at all three depths. Decode on the identical 112K continuation was 188.9 vs. 186.8 tok/s, and 313K decode was 52.8 vs. 53.1 tok/s. Peak Inkling VRAM was 11,124 MiB for both. |
| Linux sm86, Windows sm86 and sm89 | **Build verified.** The in-place GDN check accepts these GPUs. |

Inkling's profile and models are unchanged from v0.1.7.1.

### Qwen RTX 4090 throughput

| Workload | v0.1.6.5 tok/s | Corrected candidate tok/s |
| --- | ---: | ---: |
| Narrative decode, ten matched seeds | 142.04 | 142.27 |
| Code decode, five sampled runs | 256.25 | 253.77 |
| 10K prefill, five fixed-salt runs | 2,461 | 2,594 |
| 10K decode, five fixed-salt runs | 205.14 | 204.60 |
| 90K prefill, two sampled runs | 1,968 | 2,230 |
| 90K decode, two sampled runs | 109.89 | 178.30 |

The initial 10K prefill measurement favored v0.1.6.5. Both the identical-prompt replay and the fixed-salt benchmark favored the corrected candidate. A single fixed-seed narrative run was 2.8% slower. Across ten matched seeds, mean narrative throughput was 0.2% higher. At 112K, Inkling's forced continuation followed both a repetitive and a low-acceptance path on both versions. The decode comparison uses the identical continuation.

Runtime source: `648ca4defff82e6b8b87e5307ad90cea58160955` (v0.1.7.1's `b836ef1` plus the in-place GDN guard). `ggml-cuda` was recompiled for the host-side check; the CUDA kernels are unchanged. Verify downloads against `SHA256SUMS`; per-target status is in `release-manifest-v0.1.7.2.json`.
