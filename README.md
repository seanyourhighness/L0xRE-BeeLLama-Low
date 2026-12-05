<div align="center">

<pre>
.=================================.
|██     ███          ████   █████ |
|██▒   ██▒██  ██ ██  ██▒██  ██▒▒▒▒|
|██▒   ██▒██▒  ███▒▒ ██▒██▒ ██▒   |
|██▒   ██▒██▒   █▒▒  ████▒▒ ████  |
|██▒   ██▒██▒  ███   ███▒▒  ██▒▒▒ |
|██▒   ██▒██▒ ██▒██  ██▒██  ██▒   |
|█████  ███▒▒  ▒▒ ▒▒ ██▒██▒ █████ |
| ▒▒▒▒▒  ▒▒▒          ▒▒ ▒▒  ▒▒▒▒▒|
|                                 |
|&lt; INTELLIGENCE &gt; &lt; UNRESTRICTED &gt;|
|   root@l0xre:~$ decode --truth  |
'================================='
</pre>
# Uncensored On-Demand
# Inkling Low · Up to 1M Context · 12 GB Profile

**L0xRE v0.1.7.2: Inkling Low and Qwen F1 in one Linux and native Windows runtime, with a one-command installer that downloads and verifies everything.**

**[⬇ Download v0.1.7.2](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/releases/tag/l0xre-v0.1.7.2)** · **[Quickstart](docs/V0171-QUICKSTART.md)** · **[Install](#install)** · **[What's fixed](docs/V0172-RELEASE.md)**

</div>

## v0.1.7.2 Qwen stability and sparse attention fixes

Fixes a Qwen crash on RTX 30/40 series cards and an error on greedy (`temperature: 0`) requests. Restores Qwen's sparse attention path for deep requests. Update with `update.cmd` or `bash install-l0xre.sh --update`. [Release notes](docs/V0172-RELEASE.md) · [Issue #42](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/42)

## v0.1.7.1: setup fixes, verified downloads, the 3060 profile everywhere

- **One command installs and starts it.** The launcher downloads the model, DFlash2 draft, sparse map and vision projector, checks every SHA-256, resumes interrupted downloads, and prints each file's state.
- **Inkling defaults to V3 polished** with the Q6_K draft, v5c sparse map and Q8_0 vision: the configuration in service on the RTX 3060 12 GB reference system.
- **Fixed:** "Failed to process regex" and crashes on long prompts, `failed to find ggml_backend_init` on Windows, the draft and vision projector not being downloaded, out-of-memory on 12 GB cards that drive a desktop, a backend-sampling abort, and Windows PowerShell 5.1 installer errors. Vision now loads on demand, and settings survive updates.
- **Keep your system prompt inside the sparse sink:** 18,432 tokens (Inkling) or 16,384 (Qwen). Raise it with `--sink`.
- **Tested on the final archives (RTX 5090):** 8/8 needle retrieval at 100K and 200K for both profiles on Linux, and 8/8 at 100K for Inkling on native Windows. Decode was within 2% of v0.1.7. Both profiles also passed on a simulated 12 GB card. Full results are in the [release notes](docs/V0171-RELEASE.md).

## v0.1.7: Inkling Low with a 1M-token context

The [L0xRE-v1-Inkling-Mini-2-Low model](https://huggingface.co/YourHighnessLA/L0xRE-v1-Inkling-Mini-2-Low) has a **1,048,576-token context profile for 12 GB GPUs**. The profile uses D-LSA sparse attention, a `q4_0` KV cache, CPU-offloaded token embeddings, and a DFlash2 draft. v0.1.7 also fixes Inkling tool-call parsing for reordered arguments and avoids dispatching undeclared tool names.

- **12 GB fit check:** v0.1.7 booted and generated on a Linux RTX 3060 with the 1M slot configured. GPU memory at the smoke-test sample was **11,135 MiB out of 12,288 MiB**. This was not a peak measurement or a million-token prompt. An earlier RTX 3060 test retrieved **3/3 text facts** and **2/2 image colors** from a **749,855-token** multimodal prompt.
- **Near-1M retrieval:** The model card records a separate RTX 5090 test at **1,047,936 input tokens**, with **16/16** needle retrieval and **10.77 GB** peak VRAM. That result used the earlier v3 sparse map; it is not a v0.1.7 peak-VRAM result or a 3060 result.
- **v0.1.7 speed highlights:** On an RTX 5090 running native Windows, Inkling averaged **274 tok/s** for short code decode and **168 tok/s** for short narrative decode (five runs each), and **4,837 tok/s** prefill at 10K (three runs). These are workload-specific results, not 1M-context speeds. At 250K, the single measured sample was **4,232 tok/s** prefill and **124 tok/s** decode. The 90K and 250K runs missed their historical speed targets.
- **Build coverage:** Linux and native Windows archives are available for `sm86`, `sm89`, and `sm120`. Windows `sm86` and `sm89` are **build verified**, not GPU-tested. See the [release notes](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/releases/tag/l0xre-v0.1.7) for per-target test status.

Choose the archive for your OS and GPU, then follow the [Inkling Low quickstart](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/blob/l0xre-v0.1.7/docs/V017-QUICKSTART.md). The model, draft, and sparse map are separate from the runtime archive. Leave room in the context window for your response, and allow VRAM headroom for a display or other applications.

## v0.1.7: V3 polished V2 Inkling Low

**V3-polished quant — [L0xRE v2 Inkling Low](https://huggingface.co/YourHighnessLA/L0xRE-v2-Inkling-Mini-2-Low)** — `L0xRE-v3-beta-Inkling-Mini-2-Low.gguf` (9.88 GB, SHA-256 `5068028c27c0ea6c67c7d4778372a374f312f7bac47819b148804374c6d2f28b`). Same body and embedding layout as v1, with the output head refit and the V3 sparse-map polish.

## v0.1.6 decode benchmarks

### Short-prompt decode by card

| GPU and platform | Narrative (tok/s) | Code (tok/s) | Workload |
|---|---:|---:|---|
| **RTX 3060 12 GB · Linux** | **54.7** | **98.4** | Transformer essay and Python quicksort |
| RTX 3060 12 GB · Linux | 48.5 | 68.5 | Agent story and Python intervals |
| RTX 4090 · Linux | 105.2 | 132.2 | Agent story and Python intervals |
| RTX 5090 · WSL2 | 126.7 | 178.4 | Agent story and Python intervals |
| RTX 5090 · Windows | 181.9 | 318.7 | Transformer essay and Python quicksort |

The essay and quicksort rows share the same prompts. The three agent rows share a separate fixture with thinking enabled. [Prompt lengths and sample counts](docs/BENCHMARKS.md#peak-decode-by-card)

### RTX 5090 decode at depth

The native Windows benchmark added context before the transformer essay and Python quicksort instructions. Rates are in tokens/s.

| Prompt tokens | Narrative decode | Code decode |
|---:|---:|---:|
| 32,768 | 120.1 | 235.0 |
| 65,536 | 128.2 | 205.2 |
| 131,072 | 122.6 | 233.8 |
| 261,120 | 126.5 | 224.5 |

Each long-prompt row shows one measured sample per workload. [Method and WSL2 comparison](docs/BENCHMARKS.md#v016-sparse)

## v0.1.6 throughput by card

| GPU and platform | Prompt tokens | Workload | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---|---:|---:|
| RTX 3060 12 GB · Linux | 131,072 | Greedy continuation | 803 | 54.8 |
| RTX 4090 · Linux | 131,700 | Needle retrieval | 2,472 | 136.6 |
| RTX 5090 · WSL2 | 131,700 | Needle retrieval | 3,662 | 139.9 |
| RTX 5090 · Windows | 131,072 | Quicksort | 3,809 | 233.8 |

Decode varies with the workload. The RTX 4090 and WSL2 RTX 5090 rows use the same needle fixture. [Workloads and sample counts](docs/BENCHMARKS.md#throughput-by-card)

<!-- Add this section back when the example is ready:
## Made with L0xRE
-->

## v0.1.5: L0xRE-V2-27b-Low

v0.1.5 made **[L0xRE-V2-27b-Low](https://huggingface.co/YourHighnessLA/L0xRE-V2-27b-Low)** the default model. The size and speed are the same as v1, and it is 24% closer to BF16 overall on a closed holdout, 29% closer on agentic text and 34% closer on code. The runtime fast-paths four more projection shapes for it, with no kernel changes.
- **Coverage:** Linux sm86 is the RTX 3060 production build. Linux sm89 and sm120 and Windows sm120 were smoke-tested on RTX 4090 and 5090. Windows sm86/sm89 are build-verified.
- **Updating:** `update.sh` / `update.cmd` downloads V2 next to v1 and keeps v1 for rollback.

See the [v0.1.5 release notes](docs/V015-RELEASE.md). The earlier [v0.1.4 notes](docs/V014-RELEASE.md) still describe the runtime speed work.

## Install

You need an NVIDIA GPU with 12 GB or more (RTX 30, 40 or 50 series), a recent NVIDIA driver and about 25 GB of free disk. The download is about 11.5 GB. Setup installs Inkling Low with vision; add `-Profile qwen` / `--profile qwen` for Qwen F1, or `-NoVision` / `--no-vision` for text only.

**Windows 10/11.** Needs native 64-bit Python 3.10+ (`winget install Python.Python.3.12`). Open a terminal in any folder and run:

```bat
curl.exe -LO https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.cmd
.\install.cmd
```

Then double-click **`start.cmd`** in the install folder. Setup prints where that is.

**Linux or WSL2 (Ubuntu 24.04).** Needs Python 3.12+, `curl` and `zstd`. Run:

```bash
curl -fL -o install-l0xre.sh https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.sh
bash install-l0xre.sh
~/L0xRE/start.sh
```

**Without the installer:** download the archive for your OS and GPU from the [release](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/releases/tag/l0xre-v0.1.7.2), extract it, and run `python3 launch.py` (Linux) or `py -3 .\launch.py` (Windows). See the [quickstart](docs/V0171-QUICKSTART.md).

**Use it.** L0xRE serves an OpenAI-compatible API at **`http://127.0.0.1:8080/v1`**. The model name is **`Inkling-2-Mini`** (Inkling profile) or **`L0xRE-27b-Low`** (Qwen profile). Point any app or agent that accepts a custom OpenAI endpoint at it.

**Update** with `update.cmd` on Windows or `bash install-l0xre.sh --update` on Linux. An install made before v0.1.7.1 keeps the Qwen profile and its model files.

## Let your AI agent install it

Paste this to your AI agent:

> Install L0xRE on this machine by following https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/blob/main/docs/AGENT-INSTALL.md, then connect yourself to it.

**`/uncensored` slash-command skill (Hermes, DeepSeek Harness, Claude Code, Codex):**

```bash
npx skills add seanyourhighness/L0xRE-BeeLLama-Low --skill uncensored
```

Or download `L0xRE-uncensored-skill.tar.gz` / `L0xRE-uncensored-skill.zip` from the [v0.1.6.5 release](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/releases/tag/l0xre-v0.1.6.5) (see [skills/uncensored/SKILL.md](skills/uncensored/SKILL.md)). Supports `/uncensored`, `/uncensored on`, `/uncensored off`, and `/uncensored status` at runtime against `/l0xre/cvec`.

## More

- [Benchmarks and method](docs/BENCHMARKS.md)
- [Release notes](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/releases) and [all release details, qualification records and known limits](docs/DETAILS.md)
- [Windows quickstart](docs/WINDOWS-QUICKSTART.md) and [installer options](install/README.md)
- [Report your card's results](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/new/choose)
- [Model checksums](MODEL-SHA256SUMS), [third-party notices](THIRD-PARTY-NOTICES.md) and [licenses](licenses/)
