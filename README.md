# L0xRE v0.1.7.2

Run [Inkling Low V3](https://huggingface.co/YourHighnessLA/L0xRE-v2-Inkling-Mini-2-Low) or [Qwen3.8-27B Low](https://huggingface.co/YourHighnessLA/L0xRE-V2-27b-Low) locally on Linux or Windows. Inkling supports a 1M-token context slot, and Qwen supports 256K. Both have vision on demand.

[Download v0.1.7.2](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/releases/tag/l0xre-v0.1.7.2) · [Installer guide](install/README.md) · [Release notes](docs/V0172-RELEASE.md)

v0.1.7.2 fixes Qwen's speculative decode crash on RTX 30/40 cards and intermittent HTTP 500s on greedy requests. It also restores Qwen's sparse attention for long prompts. [Qwen fixes](docs/V0172-RELEASE.md#whats-fixed)

## Install

Use an NVIDIA RTX 30, 40, or 50 series GPU with at least 12 GB VRAM and a CUDA 13.3-compatible driver. Allow about 25 GB of free disk space for setup. The launcher downloads and verifies the chosen model and downloads the other profile's files on its first use.

**Windows 10/11** requires native 64-bit Python 3.10 or newer.

```powershell
curl.exe -LO https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.cmd
.\install.cmd
```

**Linux or WSL2** requires Python 3.12+, `curl`, `zstd`, and glibc 2.39+ (Ubuntu 24.04 or newer). WSL2 has been tested only on the RTX 5090. RTX 30 and 40 series GPUs under WSL2 are untested, and one RTX 3060 setup crashes at startup ([#48](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/48)). On those cards, use native Linux or Windows.

```bash
curl -fL -o install-l0xre.sh https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.sh
bash install-l0xre.sh
```

**Already installed?** In the install folder, run `update.cmd` on Windows or `./update.sh` on Linux to get the current shortcuts. The updater keeps your model files and settings.

## Start a model

Open one of these scripts in the install folder. Stop the running server before switching models.

| Mode | Windows | Linux / WSL2 | What it starts |
| --- | --- | --- | --- |
| Inkling | `start-inkling.cmd` | `./start-inkling.sh` | Inkling Low V3 with a **1,048,576-token** slot |
| Qwen | `start-qwen.cmd` | `./start-qwen.sh` | Qwen3.8-27B Low with a **262,144-token** slot |
| Inkling, Very Low VRAM | `start-inkling-very-low-vram.cmd` | `./start-inkling-very-low-vram.sh` | Inkling with **524,288 tokens**, batch **1024**, microbatch **512** |

`start.cmd` and `start.sh` open the model selected during setup. The API is OpenAI-compatible at `http://127.0.0.1:8080/v1`. Use model ID `Inkling-2-Mini` or `L0xRE-27b-Low`.

The Very Low VRAM shortcut keeps your vision setting. It saved **436 MiB** at peak in both `bench.sh` and a separate image test on a Linux RTX 4090. [Preset benchmark](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/pull/46)

## Useful launch flags

- **Try batch 1024 / microbatch 1024.** Run `start-inkling.cmd --low-vram off` on Windows or `./start-inkling.sh --low-vram off` on Linux. The automatic 12 GB desktop fallback can reduce batch sizes when a display or other apps use VRAM.
- **Use 1M context with batch 1024 / microbatch 512.** Start regular Inkling with the desktop fallback off, then pass `-ub 512` to the server. Use the commands below from the install folder.
- **Change the API port** with `--port 8081`. Use `--dry-run` to inspect the launch command before starting the server.
- **Run text only** with `--no-vision`. Vision already loads on demand for image requests.

**Linux**

```bash
./start-inkling.sh --low-vram off -- -ub 512
```

**Windows PowerShell**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "& .\start.ps1 '--profile' 'inkling' '--low-vram' 'off' '--' '-ub' '512'"
```

## Measured speeds

Rates are in tokens per second. The ~90K column measures prompts near that depth, so it shows how each setup performed on a long request.

| GPU | Model and setup | Short decode | ~90K prefill / decode |
| --- | --- | ---: | ---: |
| RTX 3060 12 GB, Linux | Inkling, v0.1.7.2 live profile | 52 chat | 753 / 59 |
| RTX 3060 12 GB, Linux | Qwen3.8-27B Low, v0.1.7.2 | 51 narrative / 96 code | 710 / 63 |
| RTX 4070 Ti 12 GB, Windows with display | Inkling V3-beta, v0.1.7 field test | 110 narrative / 178 code | 2,450 / 93 |

The 4070 Ti report used an earlier Inkling profile with a 1M slot. Its deepest measured prompt was 90,023 tokens. [RTX 4070 Ti field report](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/40) · [RTX 3060 benchmarks](docs/V0172-RELEASE.md#testing)

## More

[Agent setup](docs/AGENT-INSTALL.md) · [Benchmarks](docs/BENCHMARKS.md) · [`/uncensored` skill](skills/uncensored/SKILL.md) · [Model checksums](MODEL-SHA256SUMS) · [Licenses](licenses/) · [Report an issue](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/new/choose)
