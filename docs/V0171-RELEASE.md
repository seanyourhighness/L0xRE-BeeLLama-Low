# L0xRE v0.1.7.1

A patch release for v0.1.7. It fixes the setup problems reported on GitHub and X, adds a self-contained launcher that downloads and verifies the pinned files, and makes the RTX 3060 reference configuration the default for Inkling on every target.

## What's fixed

- **The launcher now downloads the draft and vision projector.** In v0.1.7 the installer only knew about the older Qwen release, and the Inkling launch needed hand-supplied files. `launch.py` now downloads the model, DFlash2 draft, sparse map and vision projector for the chosen profile, resumes interrupted downloads, and checks every file by SHA-256 before starting.
- **Inkling defaults to the V3 polished model with the files the RTX 3060 runs today:** the Q6_K DFlash2 draft, the v5c sparse map and the Q8_0 projector. The draft and map are now published in [YourHighnessLA/L0xRE-v2-Inkling-Mini-2-Low](https://huggingface.co/YourHighnessLA/L0xRE-v2-Inkling-Mini-2-Low).
- **"Failed to process regex" / crash on long prompts (Inkling).** Inkling's pre-tokenizer fell back to `std::regex`, which overflows on long runs of similar characters. It crashes on Linux and throws "Failed to process regex" on Windows. A native splitter replaces it. It matches the tokenizer's reference pattern exactly on 24,072 fuzzed texts. The same 110K-character request that took down a v0.1.7 server now gets a normal answer.
- **`failed to find ggml_backend_init` on Windows (#39).** v0.1.7's launcher pointed `GGML_BACKEND_PATH` at the CUDA DLL. The new launcher doesn't set it.
- **Third-party 82-tensor DFlash2 drafts (#39)** that carry their own `token_embd_norm` now load. The pinned Q6_K draft is still the tested one.
- **Out of memory on 12 GB cards that drive a desktop (#39, X).** The launcher detects a 12 GB GPU with a display attached (or less than 11.6 GB free) and switches to reduced batch sizes. Vision is now loaded on demand everywhere: the projector goes to the GPU for an image request and is released afterwards. On an RTX 5090 that lowered Inkling's peak from 12,042 to 11,588 MiB on the same requests.
- **Backend sampling crash.** Re-attaching an already initialized sampler chain (when the reasoning budget changes state mid-request) could abort the server. Chains are now reused, and a detached chain samples fully on the CPU. Backend sampling stays on.
- **A settings file that survives updates (#38).** Options saved with `--save-settings` live outside the kit (`~/.config/l0xre/settings.json`, `%APPDATA%\L0xRE\settings.json`); command-line options take priority.
- **Linux service managers:** the launcher now replaces itself with the server, so stopping it with SIGTERM stops the server instead of leaving it running. A server that has just stopped no longer reports its port as busy.
- **Windows installer on Windows PowerShell 5.1:** fixed Python detection and argument passing, which failed on the stock PowerShell.
- **Updating an older install keeps the Qwen profile** and its model files, rather than switching to Inkling.

## Sparse sink: keep the system prompt inside it

The sink is the block of leading tokens that sparse attention always reads: your system prompt, tool definitions and first message. Keep them inside it:

| Profile | Context | KV | Sink |
| --- | --- | --- | --- |
| Inkling (default) | 1,048,576 | Q4_0 | 18,432 tokens |
| Qwen F1 | 262,144 | Q4_0 | 16,384 tokens |

Qwen runs the v0.1.6.5 perf4 configuration (tile 256, top-k 16384). Its sink rises from perf4's 11,648 to 16,384; the unified v0.1.7 code had silently dropped it to 16. The compiled default sink is now 16,384. Use `--sink TOKENS` or `"sink"` in the settings file if your prompt is larger. On an RTX 5090, 90K-depth Qwen decode measured the same at sinks of 16, 11,648 and 16,384.

## Install

New installs (Windows needs native 64-bit Python 3.10+; Linux needs Python 3.12+, `curl`, `zstd`):

```bat
curl.exe -LO https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.cmd
.\install.cmd
```

```bash
curl -fL -o install-l0xre.sh https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.sh
bash install-l0xre.sh
~/L0xRE/start.sh
```

Or download the archive for your OS and GPU below, extract it, and run `python3 launch.py` (Linux) or `py -3 .\launch.py` (Windows). Add `--profile qwen` for Qwen, `--no-vision` for text only. See [the quickstart](V0171-QUICKSTART.md).

Existing installs: `update.cmd` (Windows) or `bash install-l0xre.sh --update` (Linux).

## Testing

**RTX 5090, final archives.** Linux (WSL2) and native Windows `sm120` were tested from the release archives through the installers. Each passed the following:
- chat, tool call, two image requests and reasoning-budget stress;
- a 110K-character long-input request;
- needle retrieval.

| RTX 5090 | Inkling v0.1.7.1 | Qwen v0.1.7.1 |
| --- | --- | --- |
| Retrieval, 8 similar needles | 8/8 at 100K and 200K (Linux), 8/8 at 100K (Windows) | 8/8 at 100K and 200K |
| Prefill ~10K / ~85K | 4,866 / 4,546 tok/s (Linux); 5,108 / 4,711 (Windows) | 2,583 / 2,164 tok/s |
| Short decode, narrative / code (median) | 126 / 173 tok/s | 125 / 330 tok/s |
| Steady VRAM | 11,516 MiB | 13,124 MiB |

- **Decode against v0.1.7:** Inkling ran in interleaved blocks, 10 runs per workload per version, on the same files. Narrative was −1.0% and code +0.2% (median), both within the 2% speed floor and run-to-run noise. Inkling used 430 MiB less VRAM.
- **Simulated 12 GB card:** a 20.3 GB VRAM ballast held on the 5090 left about 11.8 GB. Both profiles passed the probe, a 90K prefill at full speed and 8/8 retrieval at 100K, with no allocation errors. On a 32 GB card, Qwen's long prefills briefly use a larger workspace when the memory is free; with less memory it adapts.
- **Long-input crash:** the v0.1.7 Inkling server crashed on the long-input request; v0.1.7.1 answered it.

**Other targets.**
- **sm86 and sm89 (Linux and Windows): build verified.** Built, packaged and checksum/loader-verified, but not run from these archives on a GPU.
- **Inkling configuration in production:** this exact Inkling configuration (model, draft, map, projector and sparse settings) is in service on the RTX 3060 12 GB reference system with v0.1.7 binaries.
- **RTX 4070 Ti field test:** the same assets were field-tested on a Windows RTX 4070 Ti with v0.1.7 ([#40](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/40)), using an older sparse configuration. It reached 110 tok/s narrative, 178 tok/s code and 2,450 tok/s prefill at 90K, with an 11,169 MiB peak including the desktop.

The configured 1M (Inkling) and 256K (Qwen) slots are upper bounds. They do not promise that a full context fits or runs at these speeds on every GPU.

CUDA device code is unchanged from v0.1.7; only the host libraries were rebuilt. Runtime source: `b836ef1f2f16aab6191affc52ba91919fa866325` (from v0.1.7's `a5fc857`). Verify downloads against `SHA256SUMS`; per-target status is in `release-manifest-v0.1.7.1.json`.
