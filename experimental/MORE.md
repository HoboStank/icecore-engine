# icecore engine: the rest

The short version is in the [README](../.github/README.md) (`README.txt` in the zip). Here is everything else.

- [What I measured](#what-i-measured)
- [What the testers measured](#what-the-testers-measured)
- [Card memory](#card-memory)
- [RAM, disk and processor](#ram-disk-and-processor)
- [The command by hand](#the-command-by-hand)
- [Compare with the official build](#compare-with-the-official-build)
- [Guessing ahead (MTP)](#guessing-ahead-mtp)
- [Switching each part off](#switching-each-part-off)
- [Known limits](#known-limits)
- [Build it yourself](#build-it-yourself)

## What I measured

Qwen4-35B-A3B has 256 small "experts" in every layer and only uses 8 of them for each token. That's why it helps to keep the ones you use most on the card.

RTX 5090, driver 610.88, Windows 11, Ryzen 7 9800X3D, 64 GB RAM, Qwen4-35B-A3B Q4_K_M. Nine answers of up to 300 tokens for the writing, and a text of 10,369 tokens for the reading:

| Experts on the card | Cache | Writing, tokens/s | Reading, tokens/s | Card memory |
|---|---|---|---|---|
| half (128 of 256) | **this one** | **179.8** | **3,012** | 13,521 MiB |
| half | llama.cpp's own | 138.1 | 763 | 13,690 MiB |
| a quarter (64 of 256) | **this one** | **146.5** | **2,201** | 8,871 MiB |
| all of them | **this one** | **200.1** | **5,110** | 22,827 MiB |
| all of them | none needed | 219.3 | 11,798 | 23,661 MiB |

The cache rows use the command of `start.cmd`. The last row has everything on the card, with a bigger context (32768) and bigger blocks for reading (`-b 4096 -ub 4096`).

With a quarter I only gave llama.cpp's own cache three questions: 119 tokens/s, against 145 here on the same three.

The reading gain is for long texts. With a few short questions it read a bit slower than llama.cpp's own cache, in the one run I did.

These are for my card, on my PC. Yours will be different, because a slower PCIe slot and slower RAM matter a lot here. The first answers after a start can also be a lot slower, because a part of the model still has to come from your disk.

## What the testers measured

Four people have sent a report for 0.1.0, and all four got normal answers. Their numbers are in the README (for the 3060 its newer 0.1.2 run). They come from a few short questions, so they arent the same test as my table above. All four used a context of 8192, as the test script does, and my table has 16384 in the cache rows. The one on Linux used their own version of the script.

- **RTX 5070 Ti and 3080 Ti, 64 GB RAM:** the lookup on the card ran. Writing was 7% faster than llama.cpp's own cache on the 5070 Ti, and about the same on the 3080 Ti. Reading the short questions was slower on both. The 5070 Ti had 96 experts on the card there. With 128 its writing was 11% faster, 122.9 against 110.4, and reading was still slower.
- **RTX 3060 and 2080 Ti, 32 GB RAM:** the lookup on the card didnt run, and it used llama.cpp's way on the processor. So those two reports say nothing about my part. It was still about twice as fast at writing as no cache. On the 2080 Ti reading was slower than with no cache.

A 0.1.1 report from the 3060 then showed why it didnt run there: only part of the experts could be locked (pinned) in RAM, and then the lookup on the card switched off for all layers. Why only part could be locked there, I dont know. On my PC I made the same thing happen with a test switch, and got the same line in the log.

0.1.2 keeps the lookup on the card for the layers that are locked, and uses the slower lookup on the processor for the rest. The 3060 has run it since, the first 0.1.2 report from a 32 GB PC:

- The lookup on the card ran for 34 of 40 layers. 15,203 MiB got locked, and the next 432 MiB was refused.
- Writing was 43.0 tokens/s against 38.5 with llama.cpp's own cache, and reading the short questions 72.5 against 70.2.
- I wouldnt read too much into that gap. llama.cpp's own cache and no cache were both slower than in its 0.1.1 run (38.5 against 41.3, and 21.0 against 23.9), so perhaps the PC was busier this time. And 43.0 is about what it wrote before without the lookup on the card, 42.3 and 42.6 with the same file.

The 2080 Ti has run 0.1.2 too:

- The lookup on the card ran for 31 of 40 layers. 15,251 MiB got locked, and the next 432 MiB was refused. That's nearly where the 3060 stopped, and both PCs have 32 GB, so perhaps Windows lets one program lock only about half the RAM. My PC locked 30 GB of its 64, so I cant check that here.
- It was slower than llama.cpp's own cache: writing 47.6 tokens/s against 53.5, and reading the short questions 53.2 against 62.5.
- Our cache missed more often in the same test, 126,804 misses against 76,134. On PCIe 3 every miss costs more. Why it misses more with the same 64 slots, I dont know yet.

There is also an **RTX 2070 laptop** (8 GB card, 16 GB RAM, PCIe gen 3 x8, Linux, built from source):

- **With LFM2-8B-A1B**, a smaller model, all its experts could be locked and the lookup on the card ran for all 22 layers. So an RTX 20 card can do it. But it was slower than llama.cpp's own cache with the same memory. With 16 experts a layer it wrote 42.8 tokens/s against 66.6, and read a long text at 998 against 1,236. Why, I dont know yet.
- **With Qwen4** 16 GB of RAM is too little, so both caches used the lookup on the processor, and they were about level. With 32 experts a layer it wrote 13.7 against 13.5, and 8.1 with no cache. (The 20.3 under [RAM](#ram-disk-and-processor) was one question by hand, this is the whole test.) A text of 7,873 tokens read at 184 against 170, and 147 with no cache.

Nobody else has sent a long text with Qwen4 and the lookup on the card yet.

## Card memory

- **8 GB or more.** I made my 5090 look like an 8 GB and a 24 GB card, and what `start.cmd` picks for those fits with room to spare. But it was still a 5090.
- **6 GB is a try.** There `start.cmd` picks 16 experts, which took 5,389 MiB. It did run on my 5090 made that small, but with no room to spare, so close other programs that use the card. You can also give 8, the least possible, which took 4,769 MiB.
- **Less than 6 GB:** `start.cmd` and `test.cmd` say its too small, and start nothing.

They pick by the size of your card, not by what is free on it. If your screen, a browser or a game already uses a few GB, give a smaller number yourself.

I also ran the code for RTX 20, 30 and 40 on my 5090, and it gave normal answers. But that isnt a test on a real one. It says nothing about their speed or memory.

## RAM, disk and processor

- The server took 20.5 GB of my RAM with the cache.
- With 32 GB and 0.1.2 the lookup on the card ran for 34 of 40 layers on the RTX 3060, and for 31 of 40 on the RTX 2080 Ti, the two 0.1.2 reports from 32 GB PCs so far. [What the testers measured](#what-the-testers-measured) has the rest.
- **16 GB is too little for the lookup on the card.** `--load-mode none` needs about 20 GB of free RAM with this model. Up to 0.1.2, on a 16 GB laptop the RAM filled up, the PC froze for 14 minutes, and the server never said why. The log just stopped at `loading model`.
  Since 0.1.3 the server checks the free RAM first (in a Linux container, what the container may still use). If it's too little, it says so and loads with mmap instead, which uses llama.cpp's way on the processor. On that laptop, with an early version of the check, it was ready in 14 s. With mmap it wrote 20.3 tokens/s with the cache, against 9.3 with no cache. On Windows the check also counts 1/16 of all RAM as free, because Windows can take some back from other programs. That part is built for, not tested on a PC that is really short of RAM yet.
- The model needs about 38 GB of disk. Use an SSD, because a 14 GB part of it is read from disk as needed.
- Any 64-bit processor. The zip has a part for old ones without AVX2 too.

## The command by hand

This is what `start.cmd` runs, with the number for your card:

```
.\llama-server.exe -m model.gguf -ngl 99 --n-cpu-moe 99 --load-mode none --moe-cache-nopause 64 -c 16384 -np 1
```

- `--n-cpu-moe 99` keeps the experts in RAM.
- `--load-mode none` is needed. Without it the card cant reach the experts, and you get the slower lookup on the processor. That was half the speed for me, 73 tokens/s instead of 145 with a quarter of the experts. It needs about 20 GB of free RAM with Qwen4-35B-A3B Q4_K_M, see [RAM](#ram-disk-and-processor).
- `--moe-cache-nopause 64` is how many experts of each layer stay on the card. More is faster and takes more card memory.

If the lookup on the card cant run, the log says so when the server starts, and the reason is at the end of the line:

```
the lookup can not run on the GPU: ...
```

If only part of the experts could be locked (pinned) in RAM, 0.1.2 keeps the lookup on the card for those layers. The log and the report then say:

```
the lookup runs on the GPU for ... of 40 layers, on the CPU for ... (layers ...): ...
```

The other layers use the slower lookup on the processor. Closing other programs to free RAM can help.

If everything fits on your card, dont use the cache at all. Plain `-ngl 99` is faster.

## Compare with the official build

Download it from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), and run:

```
powershell -ExecutionPolicy Bypass -File test.ps1 -Model "C:\path\to\model.gguf" -Official "C:\path\to\official"
```

## Guessing ahead (MTP)

Qwen4 can guess the next tokens with a small helper file, and the big model checks them. It takes about 2.7 GB more card memory. Add this to the command:

```
-md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2 -ngld 99 --backend-sampling
```

With everything on the 5090 it wrote 304 and 301 tokens/s (two runs) instead of 219. That was without the cache.

## Switching each part off

Leave `--moe-cache-nopause` out and the new cache is off. The rest are environment variables, so set them before you start the server:

| Set this | What it does | Normally |
|---|---|---|
| `QWEN4_PROMPT_STAGE=0` | turns off the faster reading of prompts, saves about 0.8 GB on the card. The words can come out a bit different | on |
| `QWEN4_PROMPT_FILL=0` | reading a prompt no longer fills empty places in the cache | on |
| `QWEN4_POOL_CLASS=1` | another rule for what stays in the cache. More hits, but not faster on my card. On a slow PCIe slot (gen 3 x8, the RTX 2070 laptop with LFM2-8B-A1B) it wrote 11% faster with 16 experts a layer, and 3% slower with 8 | off |
| `GGML_CUDA_PINNED_MAX_MIB=12288` | for tests: lock (pin) at most this many MiB in RAM, to see what happens on a PC where less can be locked | no limit |
| `LLAMA_LOAD_RAM_CHECK=0` | with `--load-mode none`, loads the model like that even when there seems to be too little free RAM. Normally it checks first, and loads with mmap if the RAM is too small, because filling the RAM can freeze the PC | on |
| `LLAMA_LOAD_RAM_FREE_MIB=9000` | for tests: the check above acts as if only this many MiB of RAM are free | what your PC says |
| `QWEN4_SAME_SMALL_BATCH=1` | exact mode: guessing ahead writes exactly the same text as without it. About 13% slower with guessing on | off |

## Known limits

- With experts in RAM the words can differ a little from having everything on the card. I think that's rounding, because prompts get read in other blocks. With an earlier build I made both read one token at a time, and then all 27 answers were identical.
- The words can also differ a little from card to card. On the same three questions, the code for RTX 20, 30 and 40 wrote other answers than the code for my 5090. They were normal answers, just not word for word the same. I havent found out why.
- With `QWEN4_PROMPT_STAGE=0` the words can differ from processor to processor too. I saw that on my own PC, with two versions of the processor code.
- If only part of the experts could be pinned, the words can still differ a little from a run where all of them are. On my 5090 I only saw that when a question was 42 to 49 tokens long. Both runs used the same experts, so its rounding: the card cuts the work up in another way.
- An 8-bit context also gives slightly other words than the official build (`-ctk q8_0 -ctv q8_0`).
- Exact mode was only checked with the Q4_K_M file and 2 guessed tokens. With 2-bit and 3-bit files it isnt exact if you guess more than 4 ahead.
- It's made for Qwen4-35B-A3B, and nearly all tests are with that. LFM2-8B-A1B ran too, but slower than with llama.cpp's own cache. Other expert models may work.
- Several cards in one PC: not tested.
- It is based on llama.cpp from 4 December 2026 (59b7165), so newer llama.cpp things are missing.

## Build it yourself

Windows, with Visual Studio 2022 and the CUDA Toolkit 13.1:

```
experimental\build-windows.cmd
```

Linux, for the card in your PC:

```
experimental/build-linux.sh
build-icecore/bin/llama-server -m model.gguf -ngl 99 --n-cpu-moe 99 --load-mode none --moe-cache-nopause 64 -c 16384 -np 1
```

I havent run the Linux one myself. Two testers built it without changing anything:

- Debian, RTX 3080 Ti: CUDA 13.0 refused their compiler, GCC 16.2. With CUDA 13.5.1 it built.
- Pop!_OS 24.04 laptop, RTX 2070: CUDA 13.1, GCC 13.3, driver 595. CUDA 13.5 doesnt work with that driver. The CUDA Toolkit cant be newer than the "CUDA Version" in the top line of `nvidia-smi`, and for driver 595 that is 13.2.

`test.cmd` is only for Windows. On Linux there is `test-linux.py`, which does the same test (it needs Python 3, nothing else):

```
python3 experimental/package/test-linux.py /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
```

It writes `report.txt` for the **Test report** form. If there isnt enough free RAM for `--load-mode none`, it says so and stops, instead of freezing the PC. It doesnt have `-Official` yet.

Add `--long 10000` to also read a long text of about 10,000 tokens in each setting, because long texts are where the cache gains most. It reads the text twice and only counts the second read, and the text is the same on every PC. `test.cmd` doesnt have this yet.
