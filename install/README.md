# Guided L0xRE install

The [public catalog](catalog.json) pins the current release (v0.1.7.2): six platform/architecture runtime archives, plus the model files for each profile, all by SHA-256.

Two profiles ship in every archive:

- **`inkling`** (default): Inkling Low V3 polished, 1,048,576-token slot, DFlash2 Q6_K draft, v5c sparse map, Q8_0 vision.
- **`qwen`**: L0xRE-V2-27b-Low (Qwen F1), 262,144-token context, Q4_0 KV cache, Q8_0 vision.

Vision is on by default and loaded on demand, so text-only use keeps the projector's VRAM free. A 12 GB card that also drives a desktop gets reduced-memory settings automatically.

WSL2 has been tested only on the RTX 5090. RTX 30 and 40 series GPUs under WSL2 are untested, and one RTX 3060 setup crashes at startup ([#48](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/issues/48)). On those cards, use native Linux or Windows.

**Linux / WSL2** needs Python 3.12+, `curl`, `zstd`, glibc 2.39+ (Ubuntu 24.04 or newer) and a working NVIDIA driver:

```bash
curl -fL --retry 3 -o install-l0xre.sh https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.sh
bash install-l0xre.sh --dry-run
bash install-l0xre.sh
~/L0xRE/start.sh
```

**Native Windows** needs x64 Windows 10/11, a working NVIDIA driver and native 64-bit Python 3.10+ (`winget install Python.Python.3.12`). The CUDA runtime DLLs are bundled:

```bat
curl.exe -LO https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.cmd
.\install.cmd -DryRun
.\install.cmd
```

`install.cmd` runs `install.ps1` for you, so PowerShell's execution policy never blocks it, and takes the same options. Update with `update.cmd`.

After installing or updating, open the launcher for the model you want:

| Model | Windows | Linux / WSL2 |
| --- | --- | --- |
| Qwen | `start-qwen.cmd` | `./start-qwen.sh` |
| Inkling | `start-inkling.cmd` | `./start-inkling.sh` |
| Inkling, Very Low VRAM | `start-inkling-very-low-vram.cmd` | `./start-inkling-very-low-vram.sh` |

`start.cmd` and `start.sh` still open the profile selected during installation. Stop the current server before switching profiles. The launcher downloads any missing model files on first use.

**Inkling, Very Low VRAM** uses a 524,288-token context, batch size 1024, and microbatch size 512. It inherits the installed vision setting.

Options (Linux / Windows):

- `--profile qwen` / `-Profile qwen`: the Qwen profile instead of Inkling.
- `--no-vision` / `-NoVision`: text only; the projector is not downloaded.
- `--models-dir` / `-ModelsDir`: reuse model files you already have. Files with the pinned names and hashes are not downloaded again.
- `--gpu` / `-Gpu`: choose a GPU by index or UUID. One GPU per server.
- `--port` / `-Port`: listen port (default 8080).
- `--runtime-archive` / `-RuntimeArchive`: an already downloaded catalog archive. `--runtime-only` / `-RuntimeOnly`: set up the runtime and download models later. `--catalog` / `-CatalogPath`: an explicit local catalog.

Setup verifies the archive and every extracted file, then runs the kit's `launch.py --download-only`, which downloads the model files (resuming interrupted downloads) and checks their hashes. It prints the start command; it does not start a service or change drivers or clocks. Add `--dry-run` to `start.sh` / `start.cmd` to print the server command without starting it.

Server options such as `--sink`, `--low-vram`, `--api-key` and `--host` can be added to the start script or saved in the settings file, which survives updates (`launch.py --settings-path` prints its location). See the kit's `README.md`.

Stop the server before `--update` / `-Update`. An install made before v0.1.7.1 keeps the Qwen profile and its existing model files on update; add `--profile inkling` / `-Profile inkling` to switch. The previous runtime, receipt, launcher and models are kept: see [rollback instructions](../docs/V011-ROLLBACK.md), [release notes](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/releases) and [model checksums](../MODEL-SHA256SUMS).
