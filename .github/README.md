# icecore engine (experimental)

A changed copy of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs big expert models (MoE) when they dont fit on your NVIDIA card. Made for **Qwen4-35B-A3B**.

A model like this has 256 small "experts" in every layer and only uses 8 of them for each token. So the experts sit in your normal RAM, and the card keeps the ones you use most. llama.cpp can already do that. The difference here is that the card looks them up and fetches the missing ones **by itself**, without waiting for the processor in the middle of every token.

**This is a test version.** I have one PC with one card, an RTX 5090. It should work on the others, but nobody has tried, and that's why I am putting it out. If you have 10 minutes, please [test it](#test-it-and-tell-me) and tell me what you get, even if it just crashes.

## What I measured

RTX 5090, Windows 11, Qwen4-35B-A3B Q4_K_M, 9 chats, two runs each:

| Experts on the card | Cache | Writing, tokens/s | Card memory |
|---|---|---|---|
| half (128 of 256) | **this one** | **170 and 170** | 13,271 MiB |
| half | llama.cpp's own | 130 and 131 | 13,283 MiB |
| a quarter (64 of 256) | **this one** | **134 and 137** | 8,621 MiB |
| a quarter | llama.cpp's own | 109 and 110 | 8,633 MiB |
| all of them | none needed | 189 and 194 | 22,250 MiB |

These are for my card, on my PC. Yours will be different, because a slower PCIe slot and slower RAM matter a lot here.

## Which cards

| Card | State |
|---|---|
| RTX 5090 | tested |
| other RTX 50 | built for, not tested yet |
| RTX 40 | built for, not tested yet |
| RTX 30 | built for, not tested yet |
| RTX 20 and GTX 16 | built for, not tested yet |
| GTX 10 and older, AMD, Intel | no |

You also need:
- Windows 10 or 11, 64-bit. Linux you build yourself, see below.
- An NVIDIA driver 580 or newer.
- RAM: I have 64 GB. About 18 GB of experts get locked in RAM, so 32 GB might do, but nobody has tried.
- About 38 GB of disk for the model. An SSD, because a 14 GB part of it is read from disk as needed.
- Any 64-bit processor. The zip has a part for old ones without AVX2 too.

## Start it

1. Download the zip from Releases and unpack it. No CUDA or Visual Studio needed.
2. Get `Qwen4-35B-A3B-Q4_K_M.gguf` (36 GB) from [ggml-org on Hugging Face](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).
3. Open a terminal in the unpacked folder and run:

```
start.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M.gguf"
```

It picks a cache size for your card. Then point your chat app at `http://127.0.0.1:8080/v1`. There is no chat page in this build.

Out of memory? Put a smaller number after the model file, like `start.cmd "C:\path\to\model.gguf" 32`.

The same thing by hand:

```
llama-server.exe -m model.gguf -ngl 99 --n-cpu-moe 99 --load-mode none --moe-cache-nopause 64 -c 16384 -np 1
```

- `--n-cpu-moe 99` keeps the experts in RAM.
- `--load-mode none` is needed. Without it the card cant reach the experts, and you get the slower lookup on the processor. The log tells you.
- `--moe-cache-nopause 64` is how many experts of each layer stay on the card. More is faster and takes more card memory.

If everything fits on your card, dont use the cache at all. Plain `-ngl 99` is faster.

## Test it and tell me

```
test.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M.gguf"
```

It starts the server three times with the same questions: with this cache, with llama.cpp's own cache at the same size, and with no cache. Then it writes `report.txt`. It only talks to your own PC and sends nothing anywhere.

Read the report, then paste it into a **Test report** under Issues. Crashes and slow results are just as useful as good ones.

To compare with the official build too, download it from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), and run:

```
powershell -ExecutionPolicy Bypass -File test.ps1 -Model "C:\path\to\model.gguf" -Official "C:\path\to\official"
```

## Guessing ahead (MTP)

Qwen4 can guess the next tokens with a small helper file, and the big model checks them. It takes about 2.5 GB more card memory. Add this to the command:

```
-md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2 -ngld 99 --backend-sampling
```

With everything on the 5090 it wrote 309 tokens/s instead of 217. That was without the cache.

## Switching each part off

Leave `--moe-cache-nopause` out and the new cache is off. The rest are environment variables, so set them before you start the server:

| Set this | What it does | Normally |
|---|---|---|
| `QWEN4_PROMPT_STAGE=0` | turns off the faster reading of prompts, saves about 0.6 GB on the card | on |
| `QWEN4_PROMPT_FILL=0` | reading a prompt no longer fills empty places in the cache | on |
| `QWEN4_POOL_CLASS=1` | another rule for what stays in the cache. More hits, but not faster on my card. Perhaps it helps on a slow PCIe slot? | off |
| `QWEN4_SAME_SMALL_BATCH=1` | exact mode: guessing ahead writes exactly the same text as without it. About 7% slower with guessing on | off |

## Known limits

- With experts in RAM the words can differ a little from having everything on the card. Prompts get read in other block sizes, and that changes the rounding. When I made both read one token at a time, the words were identical.
- An 8-bit context also gives slightly other words than the official build (`-ctk q8_0 -ctv q8_0`).
- Exact mode was only checked with the Q4_K_M file and 2 guessed tokens. With 2-bit and 3-bit files it isnt exact if you guess more than 4 ahead.
- Only Qwen4-35B-A3B is tested. Other expert models may work.
- Several cards in one PC: not tested.
- It is based on llama.cpp from 4 December 2026 (59b7165), so newer llama.cpp things are missing.

## Build it yourself

Windows, with Visual Studio 2022 and the CUDA Toolkit 13.1:

```
experimental\build-windows.cmd
```

Linux, for the card in your PC. **I havent tested this one at all**, so please tell me how it goes:

```
experimental/build-linux.sh
build-icecore/bin/llama-server -m model.gguf -ngl 99 --n-cpu-moe 99 --load-mode none --moe-cache-nopause 64 -c 16384 -np 1
```

## Credits

Nearly all of this is [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and the ggml authors. Some of the speed comes from pull requests by Aman Gupta, 风起, Andrene, Miles Coviello and Pascal. The full list and the licences are in [CREDITS.md](../experimental/CREDITS.md), or `CREDITS.txt` in the zip.

I am not a master dev, and I built my part with Claude. This isnt an official llama.cpp build, so please report problems here and not to them.
