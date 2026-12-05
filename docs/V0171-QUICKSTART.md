# L0xRE v0.1.7.1 — unified Linux and Windows runtime

Choose the archive for your OS and GPU: `sm86` (Ampere RTX 30), `sm89` (Ada RTX 40), or `sm120` (Blackwell RTX 50). Extract the whole archive; `bin/` alone is not the kit. `manifest.json` records this target's build and test status.

Requirements: x86-64 with AVX2, a CUDA 13.3-compatible NVIDIA driver, and Python 3.10+. Linux needs glibc 2.39 or later. On Windows use native 64-bit Python and install the [Microsoft Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

## Start

Linux: `python3 launch.py`

Windows PowerShell: `py -3 .\launch.py`

On the first start the launcher downloads the files for the Inkling profile and checks every one by SHA-256. That is about 10.7 GB in total:

| File | Source |
| --- | --- |
| `L0xRE-v3-final-polished-Inkling-Mini-2-Low.gguf` (model) | [YourHighnessLA/L0xRE-v2-Inkling-Mini-2-Low](https://huggingface.co/YourHighnessLA/L0xRE-v2-Inkling-Mini-2-Low) |
| `Inkling-2-Mini-DFlash2-Q6_K.gguf` (DFlash2 draft) | same repository |
| `inkling2_dlsa_v5c_d256.bin` (sparse map) | same repository |
| `mmproj-Inkling-2-Mini-Q8_0.gguf` (vision) | [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) |

Later starts reuse the verified files. An interrupted download resumes on the next run. The launcher prints the state of each file (`verified`, `missing`, `BAD CHECKSUM` or `user file`) before it starts.

The server listens on `http://127.0.0.1:8080/v1` (OpenAI-compatible) and configures a 1,048,576-token slot. The configured size is an upper bound: it does not promise that a full context fits or performs the same on every GPU.

Common options:

- `--no-vision`: text only. The projector is not downloaded.

Vision is loaded on demand: the projector's weights and workspace go to the GPU for an image request and are released afterwards, so text-only use keeps that VRAM free. Each image request pays a short reload.
- `--models-dir DIR`: where model files are stored. Defaults to `~/.local/share/l0xre/models` on Linux and `%LOCALAPPDATA%\L0xRE\models` on Windows.
- `--host`, `--port`, `--api-key KEY`, `--gpu INDEX|UUID`
- `--sink TOKENS`: sparse-attention sink size (see below)
- `--profile qwen`: the Qwen F1 profile (L0xRE-V2-27b-Low and its own draft, map and projector).
- `--model`, `--draft`, `--sparse-map`, `--mmproj`: use your own file in place of the pinned default.
- `--download-only`: fetch and verify the files, then exit.
- `--print-command`: show the server command without starting it.
- To pass extra `llama-server` arguments, put them after `--`, e.g. `python3 launch.py -- --ctx-size 262144`.

Only the files pinned here have been tested together. For Inkling, use the DFlash2 Q6_K draft from the L0xRE repository. Other conversions can load, but they have not been tested with this profile.

## Sparse sink: fit your system prompt inside it

Past the first 8,192 tokens of context, attention is sparse: each step reads a selected subset of the context, plus a fixed **sink** made of the first tokens of the conversation. Keep the system prompt and the tool definitions inside it, otherwise the instructions and tool schemas beyond the sink are only seen when the selector picks them, and long sessions can lose track of them.

| Profile | Default sink |
| --- | --- |
| `inkling` | 18,432 tokens |
| `qwen` | 16,384 tokens |

The default fits a typical coding agent's system prompt plus several dozen tools. If yours is larger, raise the sink with `--sink TOKENS`, or `"sink": TOKENS` in the settings file. The value is rounded up to a multiple of 16. A larger sink uses more VRAM and makes each step slightly slower, so on a 12 GB card raise it only as far as you need. The launcher prints the active sink on startup.

## Settings that survive updates

Settings are read from `~/.config/l0xre/settings.json` on Linux and `%APPDATA%\L0xRE\settings.json` on Windows. Run `launch.py --settings-path` to print the location. This file lives outside the kit, so replacing the kit with a newer version keeps it. Options given on the command line take priority over the file. To save options, add `--save-settings`:

```
python3 launch.py --host 0.0.0.0 --port 8081 --api-key change-me --save-settings
```

`settings.example.json` lists every key.

## 12 GB cards that also run a desktop

If the GPU has 12 GB and drives a display (or has less than 11.6 GB free), the launcher switches to reduced-memory settings and says so in its output:

- Inkling: `-b 512 -ub 512`.
- Qwen: `-ub 512` and sparse cache 16384.

Prefill gets a little slower; sparse attention and output are unchanged. A 12 GB card with no display uses the full profile, the same configuration as the RTX 3060 reference system. Use `--low-vram on` or `--low-vram off` to override the automatic choice.

Verify your download against the release-level `SHA256SUMS`. The archive also contains an internal `SHA256SUMS`.
