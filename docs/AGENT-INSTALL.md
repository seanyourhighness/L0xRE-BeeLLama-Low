# Installing L0xRE: instructions for AI agents

You are an AI agent and your user asked you to install L0xRE, a local LLM server, and connect to it. Follow these steps in order. Report what you find at each step, and ask the user before anything marked **ask**.

## 1. Check the machine

Run `nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv`.

- **Supported:** an NVIDIA GPU with at least 12 GB (12,000 MiB) and compute capability 8.6 (RTX 30), 8.9 (RTX 40) or 12.0 (RTX 50).
- **Not supported:** smaller cards and other architectures. Stop and tell the user.
- **Disk:** about 25 GB free on the install drive. The download is about 11.5 GB (runtime plus models).
- **Windows:** native 64-bit Python 3.10 or newer (`py -3 --version`). If it is missing, **ask** before installing it, for example with `winget install Python.Python.3.12`.
- **Linux/WSL2:** Python 3.12+, `curl` and `zstd`, and glibc 2.39+ (Ubuntu 24.04). If any are missing, **ask** before installing them, for example with `sudo apt-get install curl zstd`.

## 2. Preview, then install

**Windows (native).** Use the `.cmd` files. They avoid PowerShell execution-policy errors, so never change the user's execution policy.

```bat
curl.exe -LO https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.cmd
.\install.cmd -DryRun
.\install.cmd -Yes
```

**Linux or WSL2:**

```bash
curl -fL -o install-l0xre.sh https://raw.githubusercontent.com/seanyourhighness/L0xRE-BeeLLama-Low/main/install/install.sh
bash install-l0xre.sh --dry-run
bash install-l0xre.sh --yes
```

Show the user the dry-run summary (GPU, package, download size, install folder) before the real install.

The default model is Inkling Low (V3 polished) with vision. Setup downloads the model, its DFlash2 draft, the sparse map and the vision projector, and checks each file's SHA-256.

Other options:
- Qwen F1 instead of Inkling: `-Profile qwen` / `--profile qwen`.
- Text only (skips the vision projector): `-NoVision` / `--no-vision`.
- Install folder: `-InstallDir` / `--dir`. The defaults are `%LOCALAPPDATA%\L0xRE` and `~/L0xRE`.
- Reuse model files the user already has: `-ModelsDir` / `--models-dir`.
- Port: `-Port` / `--port`. The default is 8080.

The installer verifies every file hash. If it reports a mismatch, stop and report it. Do not work around it.

## 3. Start the server

- **Windows:** run `start.cmd` from the install folder. Setup prints the path.
- **Linux/WSL:** run `~/L0xRE/start.sh`.

The server runs in the foreground and must keep running. Start it in its own window, or as a background process you can monitor. Add `--dry-run` to either start script to print the server command without starting it.

The first startup takes about 1–3 minutes. Poll until it answers:

```bash
curl -s http://127.0.0.1:8080/health
```

The answer `{"status":"ok"}` means it's ready.

## 4. Connect

L0xRE is an OpenAI-compatible server:

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1` |
| Model | `Inkling-2-Mini` (Inkling profile) or `L0xRE-27b-Low` (Qwen profile) |
| API key | any placeholder; none is required |
| Context window | 1,048,576 tokens (Inkling) or 262,144 tokens (Qwen). These are upper bounds; leave room for the reply. |

Keep the agent's system prompt and tool definitions shorter than the sparse **sink**: 18,432 tokens for Inkling, 16,384 for Qwen. The sink is always attended; text past it is only reached through sparse selection in long sessions. If your prompt is larger, add `--sink TOKENS` to the start script.

Configure yourself, or the app the user named, to use this endpoint, then send one short test message. Check the answer, and report `timings.predicted_per_second` (decode speed) to the user.

## 5. If something is wrong

| Symptom | What to do |
|---|---|
| `unable to allocate` / out of memory on a 12 GB card | Other programs are using GPU memory. **Ask** before closing any of them. On a 12 GB card that drives a display the launcher switches to reduced-memory settings automatically; `--low-vram on` forces them. |
| `failed to find ggml_backend_init` (Windows) | A hand-written launch set `GGML_BACKEND_PATH`. Use `start.cmd`, or `launch.py` in the runtime folder. |
| `Failed to process regex` or a crash on a long prompt | Fixed in v0.1.7.1. Update with `-Update` / `--update`. |
| `wrong number of tensors; expected 82, got 81` | A third-party draft file. Use the pinned draft the launcher downloads. |
| `running scripts is disabled on this system` | Use `install.cmd` / `start.cmd` instead of the `.ps1` files. |
| `Native 64-bit Python 3.10+ is required` | **Ask**, then install Python (see step 1) and re-run the installer. |

Do not edit files in the install folder, and do not change GPU drivers or clocks. User settings belong in the settings file (`launch.py --settings-path` prints it).

## Updating and rolling back

- **Update:** Windows `update.cmd`; Linux `bash install-l0xre.sh --update`. An install made before v0.1.7.1 keeps the Qwen profile and its existing model files; add `-Profile inkling` / `--profile inkling` to switch.
- **Rollback to the previous version:** add `-Rollback` / `--rollback` to the install command.

Stop the server before either one.
