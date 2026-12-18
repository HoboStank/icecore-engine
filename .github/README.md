<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg">
  <img alt="icecore engine: big expert models (MoE) that dont fit on your NVIDIA card" src="../assets/banner-light.svg">
</picture>

# icecore engine (experimental)

A changed copy of [llama.cpp](https://github.com/ggml-org/llama.cpp) for big expert models (MoE) that dont fit on your NVIDIA card. Made for **Qwen4-35B-A3B**.

The experts sit in your normal RAM, and the card keeps the ones you use most. llama.cpp can already do that. Here the card looks them up and fetches the missing ones **by itself**, without waiting for the processor in the middle of every token.

**This is a test version.** Against llama.cpp's own cache it wrote 30% faster on my RTX 5090, 7 to 11% faster on a 5070 Ti and about the same on a 3080 Ti. So I need more results, good or bad.

## Test it in 4 steps

1. Download the zip from [Releases](https://github.com/HoboStank/icecore-engine/releases) and unpack it. No CUDA or Visual Studio needed.
2. Get Qwen4-35B-A3B Q4_K_M (33 GB) from [ggml-org on Hugging Face](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF). It comes as 3 files, `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` and two more. Put all 3 in one folder.
3. Open a terminal in the unpacked folder and run:

```
.\test.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
```

Give it the first file, it finds the other two.

4. Read `report.txt`, then paste it into a **Test report** under [Issues](https://github.com/HoboStank/icecore-engine/issues). Issues are public.

It asks the same questions with this cache, with llama.cpp's own cache at the same size, and with no cache. It only talks to your own PC and sends nothing anywhere. Crashes and slow results are just as useful.

If it says **the lookup on the card did NOT run**, or ran only for some layers, you cant compare the two caches. Please send that report too, it has the reason in it.

## Results so far

Tokens per second: **this one** / llama.cpp's own cache / no cache.

| Card | RAM, system | Experts on the card | Writing | Reading short questions |
|---|---|---|---|---|
| RTX 5090 (mine) | 64 GB, Windows 11 | 128 of 256 | **179.8** / 138.1 / - | - |
| RTX 5070 Ti | 64 GB, Windows 10 | 96 | **104.8** / 98.2 / 37.3 | **125.2** / 151.7 / 86.9 |
| RTX 5070 Ti | 64 GB, Windows 10 | 128 | **122.9** / 110.4 / 41.7 | **164.6** / 192.6 / 97.1 |
| RTX 3080 Ti | 64 GB, Debian | 64 | **84.4** / 83.9 / 41.9 | **121.0** / 129.2 / 113.8 |
| RTX 3060 (0.1.2) | 32 GB, Windows 11 | 64 | **43.0** / 38.5 / 21.0 | **72.5** / 70.2 / 59.3 |
| RTX 2080 Ti (0.1.2) | 32 GB, Windows 11 | 64 | **47.6** / 53.5 / 23.1 | **53.2** / 62.5 / 60.2 |

On the 3060 and the 2080 Ti only part of the experts could be locked (pinned) in RAM, so the lookup on the card ran for 34 and 31 of 40 layers. On the 2080 Ti it was slower than llama.cpp's own cache. Dont read too much into these two, [here's why](https://github.com/HoboStank/icecore-engine/blob/icecore/experimental/MORE.md#what-the-testers-measured).

Short questions mostly read slower than with llama.cpp's own cache. Long texts are where it gains: 3,012 against 763 on my 5090. On an RTX 2070 laptop a smaller model read them slower, and nobody else has sent one with Qwen4 and the lookup on the card yet.

## Which cards

| Card | State |
|---|---|
| RTX 5090, 5070 Ti, 3080 Ti | tested |
| RTX 3060 | tested, lookup on the card for 34 of 40 layers |
| RTX 2080 Ti | tested, lookup on the card for 31 of 40 layers, slower than llama.cpp's own cache |
| RTX 2070 laptop | lookup on the card only with a smaller model |
| other RTX 20 to 50, GTX 16 | built for, not tested yet |
| GTX 10 and older, AMD, Intel | no |

You also need:
- 8 GB of card memory or more. [6 GB is a try](https://github.com/HoboStank/icecore-engine/blob/icecore/experimental/MORE.md#card-memory).
- An NVIDIA driver 580 or newer.
- RAM: 64 GB worked. 32 GB: two 0.1.2 reports so far, the 3060 and the 2080 Ti. 16 GB is too little for the lookup on the card. Since 0.1.3 the server checks the free RAM first, and if it's too little it loads with mmap and uses the slower lookup on the processor. On a 16 GB Linux laptop an early version of this check was ready in 14 s instead of freezing. On a 16 GB Windows PC it's built for, not tested yet. See [RAM](https://github.com/HoboStank/icecore-engine/blob/icecore/experimental/MORE.md#ram-disk-and-processor).
- About 38 GB of disk, on an SSD.
- Windows 10 or 11, 64-bit. Linux you [build yourself](https://github.com/HoboStank/icecore-engine/blob/icecore/experimental/MORE.md#build-it-yourself).

## Start it

```
.\start.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
```

Then point your chat app at `http://127.0.0.1:8080/v1`. There is no chat page in this build.

It picks a cache size for your card, but it doesnt see what other programs already use there. Out of memory, or a lot slower than you expected? Windows doesnt always say it when the card is full. Put a smaller number after the model file, like `.\start.cmd "C:\path\to\model.gguf" 32`. Same for `test.cmd`.

If everything fits on your card, dont use this cache. Plain `-ngl 99` is faster.

**Talk about it:** questions, ideas and your setups are welcome in the icecore Facebook group,
[icecore: local AI lab](https://www.facebook.com/groups/icecorelab). Test reports and bugs go in **Issues**, so they dont get lost in a feed.

## Support icecore

icecore is free. If it's useful to you, you can support the work on it with a one-time tip or a small monthly amount. It's
a thank-you, not a purchase. Testing it on your card helps just as much as money.

<a href="https://github.com/sponsors/HoboStank"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/support/github-sponsors-dark.svg"><img alt="Sponsor on GitHub" src="../assets/support/github-sponsors-light.svg"></picture></a>
<a href="https://ko-fi.com/icecore"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/support/ko-fi-dark.svg"><img alt="Tip on Ko-fi" src="../assets/support/ko-fi-light.svg"></picture></a>

## The rest

The code is on the `icecore` branch. To build it yourself, get it with `git clone -b icecore https://github.com/HoboStank/icecore-engine.git`.

[MORE.md](https://github.com/HoboStank/icecore-engine/blob/icecore/experimental/MORE.md) (`MORE.txt` in the zip) has all my measurements, the command by hand, guessing ahead, the switches, the known limits and how to build it.

Nearly all of this is llama.cpp by Georgi Gerganov and the ggml authors, with pull requests by others, see [CREDITS.md](https://github.com/HoboStank/icecore-engine/blob/icecore/experimental/CREDITS.md) (`CREDITS.txt` in the zip). Everyone who tests it is in [CONTRIBUTORS.md](https://github.com/HoboStank/icecore-engine/blob/icecore/experimental/CONTRIBUTORS.md). I am not a master dev, and I built my part with Claude. This isnt an official llama.cpp build, so please report problems here and not to them.
