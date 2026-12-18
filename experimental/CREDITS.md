# Credits and licences

Nearly all of this is **llama.cpp**, by Georgi Gerganov and the ggml authors: https://github.com/ggml-org/llama.cpp (MIT).
This is a copy of it with changes on top. It is not an official llama.cpp build, and the llama.cpp people have nothing to do with it. Please don't send them bugs you find here.

## What is on top of llama.cpp 59b7165

| Change | By |
|---|---|
| Expert cache with its lookup on the card (`--moe-cache-nopause`). It builds on llama.cpp's own expert cache (`--moe-cache-mib`) | HoboStank |
| Exact mode (`QWEN4_SAME_SMALL_BATCH`) | HoboStank |
| The lookup on the card for only the layers whose experts could be locked (pinned), and pinning in pieces of 512 MiB (0.1.2) | HoboStank |
| A RAM check before `--load-mode none`, with mmap when too little is free (0.1.3) | HoboStank |
| The cache's shelf as JSON (`GET /moe-cache`) (0.1.3) | HoboStank |
| The test scripts `test.cmd` and `test-linux.py` | HoboStank |
| [#33702](https://github.com/ggml-org/llama.cpp/pull/33702) and [#33778](https://github.com/ggml-org/llama.cpp/pull/33778): Qwen4 guessing ahead (MTP) | Aman Gupta |
| [#33868](https://github.com/ggml-org/llama.cpp/pull/33868): the running memory's small steps joined | Aman Gupta |
| [#33707](https://github.com/ggml-org/llama.cpp/pull/33707): the streams' join takes in its gate | 风起 (3219378872) |
| [#33819](https://github.com/ggml-org/llama.cpp/pull/33819): a shortcut for TOP_K | Andrene |
| [#33682](https://github.com/ggml-org/llama.cpp/pull/33682): sparse attention reads only the rows it needs | Miles Coviello and Pascal (ServeurpersoCom) |

Our own changes were written with Claude. Each change is one commit with its author, so `git log` shows who did what.

The people who tested it and sent reports are in [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Licences

Our changes are under the MIT licence, the same as llama.cpp. The full texts are in the `licenses` folder of the download.

| Part | Licence |
|---|---|
| llama.cpp and ggml | MIT |
| cpp-httplib, nlohmann/json, the matrix code from llamafile (Mozilla) | MIT |
| xxHash | BSD 2-Clause |
| stb_image, miniaudio, subprocess.h, sha1, sha256 | public domain (or MIT, your choice, for the first two) |
| `cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll` | NVIDIA CUDA Toolkit EULA. Unchanged, for use with this program only |
| `vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`, `vcomp140.dll` | Microsoft Visual Studio 2022 redistributable files, unchanged |

The NVIDIA and Microsoft files are not open source, and the MIT licence does not cover them.
