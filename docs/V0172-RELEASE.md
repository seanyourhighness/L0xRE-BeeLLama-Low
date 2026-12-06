# L0xRE v0.1.7.2

On the RTX 3060, Qwen's deep-decode replay was 3.8% slower than v0.1.6.5. This release ships with that measured tradeoff to fix the crashes and greedy request errors. The packaged build matched Inkling throughput on the captured live profile.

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
| Linux sm89 (RTX 4090, native Linux) | **Qwen** passed 10/10 alternating greedy and sampled requests. Compared with v0.1.6.5, the corrected profile cleared the 2% slowdown limit on the paired workloads below. **Inkling** retrieved the expected value in raw completion at 20K, 112K, and 313K with both builds. Prefill was within 1% at all three depths. Decode on the identical 112K continuation was 188.9 vs. 186.8 tok/s, and 313K decode was 52.8 vs. 53.1 tok/s. Peak Inkling VRAM was 11,124 MiB for both. |
| Linux sm86 (RTX 3060, native Linux) | **Qwen** passed 10/10 alternating greedy and sampled requests. One sampled 86,785-token run showed lower draft acceptance and decode throughput. The RTX 3060 measurements below document the difference. |
| Windows sm86 and sm89 | **Build verified.** The in-place GDN check accepts these GPUs. |
| Linux sm86 and sm89 under WSL2 | **Untested.** One WSL2 RTX 3060 setup with driver 621.47 aborts with `free(): invalid pointer` during CUDA startup, before the server opens its port ([#48](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/48)). We could not reproduce the crash on the WSL2 RTX 5090. |

The RTX 3060 and RTX 4090 runs used native Ubuntu 24.04.5 with NVIDIA driver 620.70.06. The RTX 5090 Linux runs used WSL2 with driver 617.42.

Inkling's profile and models are unchanged from v0.1.7.1.

### Packaged Inkling on the RTX 4090 and RTX 3060

These runs compared the default Inkling V3 profile in the installed v0.1.7.1 and v0.1.7.2 Linux archives.

| GPU | Workload | v0.1.7.1 tok/s | v0.1.7.2 tok/s |
| --- | --- | ---: | ---: |
| RTX 4090 | Short decode | 127.65 | 127.27 |
| RTX 4090 | 20K prefill | 4,224.35 | 4,240.67 |
| RTX 4090 | 20K decode | 77.51 | 77.49 |
| RTX 4090 | 89K prefill | 3,632.38 | 3,637.91 |
| RTX 4090 | 89K decode | 205.55 | 213.22 |
| RTX 3060 | Short decode | 45.44 | 45.46 |
| RTX 3060 | 20K prefill | 917.55 | 917.39 |
| RTX 3060 | 20K decode | 25.51 | 25.56 |
| RTX 3060 | 89K prefill | 756.65 | 756.82 |
| RTX 3060 | 89K decode | 74.90 | 68.69 |

Both versions retrieved the expected value at 88,818 tokens and missed the 19,993-token fixture. Peak VRAM was 11,398 MiB on the 4090 and 11,067 MiB on the 3060 for both versions. The 4090 produced identical output tokens on the measured 89K continuation. On the first 3060 run, the output diverged at token two and draft acceptance changed from 74% to 65%. The estimated verify step took 77 ms on both. The 8.3% throughput difference prompted the replays below.

One short chat with the captured live 3060 settings ran at 51.74 tok/s on the deployed runtime and 51.71 tok/s on the candidate. Both served the 1,048,576-token profile and used 11,329 MiB after the request.

The RTX 3060 replay used two cold 89K prompts on the stock profiles and replayed the original prompt on the captured live profile. Both builds retrieved the answer in all three pairs.

| RTX 3060 replay | Reference prefill / decode tok/s | Candidate prefill / decode tok/s |
| --- | ---: | ---: |
| Stock, original 88,818-token prompt | 753.25 / 69.29 | 753.15 / 69.04 |
| Stock, second 88,929-token prompt | 755.60 / 74.77 | 755.66 / 22.71 |
| Live profile, original prompt | 751.68 / 58.93 | 752.53 / 59.16 |

On the original prompt, the two runtimes produced identical continuations with identical draft acceptance within each pair. On the second prompt they produced the same first 11 tokens, including the correct answer, then diverged during the forced 128-token completion. The control repeated a nine-token pattern and accepted 106 of 146 draft tokens. The candidate accepted 53 of 490. Estimated verify step time was 77.2 ms on the control and 74.6 ms on the candidate. The 3060 archives have identical CUDA device code between versions.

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

### Qwen RTX 3060 throughput

| Workload | v0.1.6.5 tok/s | Corrected candidate tok/s |
| --- | ---: | ---: |
| Narrative decode, five matched seeds | 53.09 | 50.99 |
| Code decode, five matched seeds | 102.08 | 96.06 |
| 10K prefill, three fixed-salt runs | 824.61 | 844.20 |
| 10K decode, three fixed-salt runs | 93.56 | 95.49 |
| 90K prefill, one fixed-salt run | 668.11 | 671.46 |
| 90K decode, one fixed-salt run | 66.09 | 44.20 |

Host CPU utilization averaged 2.4% in both runs, and the RTX 4090 was idle in the checks. The short decode differences varied by seed. At 86,785 input tokens, draft acceptance was 67% on v0.1.6.5 and 38% on the candidate. The estimated time per verify step was about 80 ms on both. Both launchers used the full 12 GB profile and the same target microbatch, draft microbatch, and seven-token draft limit. The reference fell back to CPU sampling, and the candidate used a larger leading attention region of 16,384 tokens instead of 11,648.

The cold replay used the same 86,785-token prompt and sampler seed in all four arms.

| RTX 3060 Qwen replay | Prefill tok/s | Decode tok/s | Accepted / drafted |
| --- | ---: | ---: | ---: |
| v0.1.6.5, CPU, 11,648-token sink | 693.31 | 65.41 | 104 / 156 |
| v0.1.7.2 default, 16,384-token sink | 709.78 | 62.94 | 103 / 163 |
| v0.1.7.2, CPU, 16,384-token sink | 709.01 | 60.70 | 103 / 163 |
| v0.1.7.2, CPU, 11,648-token sink | 729.24 | 42.07 | 90 / 246 |

The candidate's two sampling modes produced identical output at the default sink size. The smaller sink changed the continuation and reduced draft acceptance further. Estimated verify time was 79–84 ms across all four arms. The original 33% decode drop shrank to 3.8% on the default-profile replay.

Runtime source: `648ca4defff82e6b8b87e5307ad90cea58160955` (v0.1.7.1's `b836ef1` plus the in-place GDN guard). `ggml-cuda` was recompiled for the host-side check; the CUDA kernels are unchanged. Verify downloads against `SHA256SUMS`; per-target status is in `release-manifest-v0.1.7.2.json`.
