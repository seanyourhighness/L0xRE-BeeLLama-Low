# L0xRE v0.1.7 quickstart

Download the archive matching your operating system and GPU from the [v0.1.7 release](https://github.com/seanyourhighness/L0xRE-BeeLLama-Low/releases/tag/l0xre-v0.1.7): `sm86` for RTX 30, `sm89` for RTX 40, and `sm120` for RTX 50. Verify the download with the release-level `SHA256SUMS`, then extract the whole kit. See the release page and `manifest.json` for exactly what was tested. **Build verified** is not a claim of GPU runtime qualification.

## Inkling Low

Get [L0xRE-v1-Inkling-Mini-2-Low](https://huggingface.co/YourHighnessLA/L0xRE-v1-Inkling-Mini-2-Low), a compatible Inkling-2-Mini DFlash2 draft GGUF, and an Inkling D-LSA sparse map. The model repository provides a v3 map. The v0.1.7 runtime checks used the v5c map, so using the public v3 map is a different configuration and does not inherit the v5c results. No model weights, drafts, projectors or sparse maps are bundled in the runtime archives. For vision, the [Q8_0 projector](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/0bdc580634ceac4c4d921f452777bf44228de9af/mmproj-Inkling-2-Mini-Q8_0.gguf) is optional.

Linux (from the extracted directory):

```sh
python3 launch.py --profile inkling \
  --model /path/to/L0xRE-v1-Inkling-Mini-2-Low.gguf \
  --draft /path/to/Inkling-2-Mini-DFlash2-Q6_K.gguf \
  --sparse-map /path/to/inkling2_dlsa_v5c_d256.bin
```

Native Windows (PowerShell, from the extracted directory):

```powershell
py -3 .\launch.py --profile inkling --model 'D:\models\L0xRE-v1-Inkling-Mini-2-Low.gguf' --draft 'D:\models\Inkling-2-Mini-DFlash2-Q6_K.gguf' --sparse-map 'D:\models\inkling2_dlsa_v5c_d256.bin'
```

Adjust the filenames and paths to your files. `--mmproj` enables vision when supplied. The default endpoint is `127.0.0.1:8080`; `--print-command` shows the generated command without loading the model. Qwen F1 uses `--profile qwen` with its own model, draft and map. These kits use their bundled launcher; the v0.1.6.5 installer catalog is unchanged.

Requirements: x86-64/AVX2, an NVIDIA driver compatible with CUDA 13.3, Python 3.10+ for the launcher, glibc 2.39+ for Linux, and the [x64 Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) for Windows. Context size and peak VRAM are not certified for every GPU.

The runtime binaries are all from `a5fc857385c159947a417ffcf51ba6b22a8f3d1a`. The GitHub release tag references the documentation in this distribution repository, not the private runtime source tree.
