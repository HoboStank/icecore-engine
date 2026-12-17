#!/usr/bin/env python3
"""The test of test.ps1, for Linux. Python 3.8 or newer, standard library only.

Starts llama-server three times with the same questions and writes a report:
  1. our cache, lookup on the card   2. llama.cpp's own cache, same memory   3. no cache, experts on the processor
Each setting: 3 questions x 3 rounds, temperature 0, 300 tokens, the first round only warms up (as test.ps1).
It uses 127.0.0.1 only and sends nothing anywhere.

  python3 experimental/package/test-linux.py MODEL.gguf [--slots N] [--long TOKENS] [--exe path/to/llama-server] [--out report.txt]

--long 10000 also reads a long text (about that many tokens) in each setting: that's where the cache gains most.

For a model in several files, give the first one (...-00001-of-00003.gguf).
Before it starts, it checks that there is enough free RAM for --load-mode none (--force skips that).
Names and folders are taken out of the report, and it is written again before each step, so there is one even if
the PC stops.
"""
import argparse
import json
import os
import random
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

VERSION = "0.1.3"
FELLBACK = re.compile(r"the lookup can not run on the GPU|using the lookup on the CPU|MoE cache is disabled")
RATE = re.compile(r"lookup after \d+ small")
PARTLY = re.compile(r"the lookup runs on the GPU for \d+ of \d+ layers|the CPU lookup uses the same")
PINNED = re.compile(r"could not pin [\d.]+ MiB of RAM")
NOFIT = re.compile(r"--load-mode \w+ needs [\d.]+ MiB of RAM|loaded again with mmap")   # too little free RAM
INFO = re.compile(r"llama_moe_cache|MoE cache|ggml_cuda_init|slots per layer|prompt mode")
QUESTIONS = [
    "Write a Python function that checks whether a text is a palindrome, and explain it.",
    "Give me a simple recipe for pumpkin soup for four people.",
    "Explain in about 200 words how a lighthouse works.",
]


WORDS = ("the of and to in is was for on that with as by at from it this be are which or an has have had not were "
         "their one all new more also two first time after other many some years city water light house river people "
         "made school work power north south found built known called during between under small large early later "
         "ship stone road land town tower coast harbour station village market church bridge island valley forest "
         "lamp keeper night storm wind sea wave rock signal beam glass lens oil fire mile sailor captain winter").split()


def long_text(tokens, seed=1):
    """A fixed text of about this many tokens: the same words in the same order on every PC, so runs compare."""
    rnd, out, n = random.Random(seed), [], 0
    while n < tokens / 1.1:                                    # about 1.1 tokens a word (7056 for 6415 words)
        k = rnd.randint(8, 18)
        out.append(" ".join(rnd.choice(WORDS) for _ in range(k)).capitalize() + ".")
        n += k
    return " ".join(out)


def smi(what):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return out[0].strip() if out else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def free_port(port):
    for _ in range(10):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                port += 1000
    raise RuntimeError("no free port")


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def rss_gb(pid):
    try:
        kb = int(re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text()).group(1))
        return kb / 1024 ** 2
    except (OSError, AttributeError):
        return None


def failure(step, e, p):
    if p and p.poll() is not None:
        return f"the server stopped {step}, with exit code {p.returncode}"
    return f"{step}: {e}"


def measure(name, exe, model, more, ours, logdir, port, long=0):
    out = {"name": name, "ok": False, "size": 0.0, "texts": [], "log": [], "note": None, "why": None,
           "long_why": None}
    log = logdir / (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") + ".log")
    port = free_port(port)
    url = f"http://127.0.0.1:{port}"
    before = smi("memory.used")
    ctx = max(8192, long + 1024)
    cmd = [exe, "-m", model, "-ngl", "99", "--n-cpu-moe", "99", "--load-mode", "none", "-c", str(ctx), "-np", "1",
           "--host", "127.0.0.1", "--port", str(port)] + more
    print(f"\n{name}\n  {' '.join(Path(c).name if c == model else c for c in cmd[1:])}")
    step = "while starting"
    p = None
    with open(log, "wb") as fh:
        try:
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
            step = "while loading"
            t0 = time.time()
            while True:
                time.sleep(1)
                if p.poll() is not None:
                    raise RuntimeError(f"the server stopped (exit {p.returncode})")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as r:
                        if json.load(r).get("status") == "ok":
                            break
                except OSError:
                    pass
                if time.time() - t0 > 900:
                    raise RuntimeError("not ready after 15 minutes")
            print(f"  loaded in {time.time() - t0:.0f} s")
            n = ms = rn = rms = 0.0
            i = 0
            for rnd in range(3):
                for q in QUESTIONS:
                    i += 1
                    step = f"in answer {i} of 9"
                    r = post(url + "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 300,
                        "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
                    if rnd == 0:
                        out["texts"].append(r["choices"][0]["message"]["content"])
                        continue
                    t = r["timings"]
                    n += t["predicted_n"]; ms += t["predicted_ms"]; rn += t["prompt_n"]; rms += t["prompt_ms"]
            out["write"], out["read"] = 1000 * n / ms, 1000 * rn / rms
            after = smi("memory.used")
            out["card"] = int(after) - int(before) if before and after else None
            out["before"] = int(before) if before and after else None
            out["ram"] = rss_gb(p.pid)
            out["ok"] = True
            print(f"  writing {out['write']:.1f} tokens/s, reading {out['read']:.1f} tokens/s, card {out['card']} MiB")
            if long:                                           # last, so if it fails the numbers above still count
                try:
                    text = "Say in one sentence what this text is about.\n\n" + long_text(long)
                    for k in range(2):                         # the first read warms the cache up, the second counts
                        step = f"while reading the long text ({k + 1} of 2)"
                        r = post(url + "/v1/chat/completions", {
                            "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 20,
                            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
                    t = r["timings"]
                    out["long"] = (t["prompt_n"], 1000 * t["prompt_n"] / t["prompt_ms"])
                    print(f"  long text: {out['long'][0]} tokens read at {out['long'][1]:.1f} tokens/s")
                except Exception as e:  # noqa: BLE001
                    out["long_why"] = failure(step, e, p)
                    print(f"  long text: FAILED, {out['long_why']}")
        except Exception as e:  # noqa: BLE001 - every failure goes in the report, as test.ps1 does
            out["why"] = failure(step, e, p)
        finally:
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
    lines = log.read_text(errors="replace").splitlines()
    for l in lines:
        m = re.search(r"MoE cache size =\s*([\d.]+) MiB", l)
        if m:
            out["size"] += float(m.group(1))
    ramlog = [l for l in lines if NOFIT.search(l)][:2]
    why = [l for l in lines if FELLBACK.search(l)][:4]
    part = [l for l in lines if PARTLY.search(l)][:2]
    pins = [l for l in lines if PINNED.search(l)]
    hits = [l for l in lines if RATE.search(l)]
    out["log"] = ramlog + why + part + pins[:1] + pins[1:][-1:]
    out["log"] += [l for l in lines if INFO.search(l) and not (NOFIT.search(l) or FELLBACK.search(l) or PARTLY.search(l) or RATE.search(l))][:20]
    out["log"] += hits[:1] + (hits[-1:] if len(hits) > 1 else [])
    short = None
    for l in ramlog:
        m = re.search(r"needs ([\d.]+) MiB of RAM.* plus about ([\d.]+) MiB.* only ([\d.]+) MiB is free", l)
        if m:
            short = (f"too little RAM was free: {m.group(3)} MiB, and the model needs {m.group(1)} MiB plus about {m.group(2)}. "
                     "So the server loaded it with mmap instead of --load-mode none. Close other programs and run the test again")
    if ours and (why or any("CPU lookup" in h for h in hits)):
        reason = "the log gave no reason"
        for w in why:
            m = re.search(r"(can not run on the GPU: |impl: (?=.*MoE cache is disabled))(.+)", w)
            if m:
                reason = m.group(2)
                break
        reason = short or reason
        out["name"] += " (the lookup on the card did NOT run)"
        out["note"] = ("The lookup on the card did NOT run, so these numbers don't show what it can do. "
                       f"Don't compare them with llama.cpp's own cache. Reason: {reason}")
    elif ours and part:
        m = re.search(r"runs on the GPU for (\d+) of (\d+) layers, on the CPU for (\d+)", part[0])
        if m:
            out["name"] += f" (the lookup on the card ran for {m.group(1)} of {m.group(2)} layers)"
            out["note"] = (f"Only part of the experts could be locked (pinned) in RAM, so the lookup on the card ran for "
                           f"{m.group(1)} of {m.group(2)} layers. The other {m.group(3)} used the slower lookup on the processor.")
    elif short:
        out["name"] += " (loaded with mmap)"
        out["note"] = f"Loaded with mmap, because {short}."
    if not out["ok"] or out["long_why"]:
        out["log"] += ["its last lines:"] + [l for l in lines if not RATE.search(l)][-12:]
    if not out["ok"]:
        print(f"  FAILED, {out['why']}")
    if out["note"]:
        print(f"  {out['note']}")
    out["logfile"] = str(log)
    return out


def add_card_notes(rows, mib):
    """Does the card memory add up? As test.ps1: the run with no cache shows what the rest of the model takes, so a run
    with a cache should take that and its cache. In the testers' first 8 sets of runs it did, within 219 MiB. If it
    doesn't, something else used the card too, and the speeds can't be compared."""
    rest = rows[-1].get("card") if rows[-1]["ok"] else None
    known = rest is not None
    for r in rows:
        if not r["ok"] or r["card"] is None or r["size"] <= 0:
            continue
        need = int(r["size"]) + (rest if known else 0)
        takes = f"its cache and the rest of the model take {need} MiB" if known else f"its cache alone takes {need} MiB"
        free = mib - r["before"]
        if r["card"] < need - (1000 if known else 0) or (known and r["card"] > need + 1000):
            say = f"The card memory doesn't add up: {r['card']} MiB measured, but {takes}."
        elif free < need:
            say = f"The card was too full: {free} MiB were free before it, but {takes}."
        else:
            continue
        say += (" Perhaps another program used the card too. Don't compare these speeds. "
                "Close other programs that use the card, and run the test again.")
        r["note"] = "\n  ".join(x for x in (r["note"], say) if x)
        print(f"\n{r['name']}\n  {say}")


def model_gib(model):
    """The size of the model, with all its parts if it is split (...-00001-of-00003.gguf)."""
    p = Path(model)
    m = re.match(r"(.+)-\d{5}-of-(\d{5})\.gguf$", p.name)
    if not m:
        return p.stat().st_size / 1024 ** 3
    parts = [p.with_name(f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf") for i in range(1, int(m.group(2)) + 1)]
    missing = [x.name for x in parts if not x.is_file()]
    if missing:
        sys.exit(f"The model is split into {int(m.group(2))} files, and these are missing: {', '.join(missing)}")
    return sum(x.stat().st_size for x in parts) / 1024 ** 3


def hide_private(text, folders=()):
    """Takes private names out: the folders of the model (as given and with links followed), the server, this script
    and the report (logs of a failed load can name the model's full path, under /mnt or /srv as well as under home),
    then home, the user name and the PC's name."""
    for f in sorted({str(x) for x in folders if len(str(x)) > 1}, key=len, reverse=True):
        text = text.replace(f, "<folder>")
    home = str(Path.home())
    if len(home) > 1:
        text = text.replace(home, "~")
    names = [(n, mark) for n, mark in ((socket.gethostname(), "<pc>"), (os.environ.get("USER", ""), "<user>")) if len(n) > 2]
    for n, mark in sorted(names, key=lambda x: len(x[0]), reverse=True):   # whole names only, so "pi" can't eat "pinned"
        text = re.sub(r"(?<![\w.-])" + re.escape(n) + r"(?![\w-])", mark, text)
    return text


def report(facts, rows, folders=(), now=""):
    t = [f"icecore-engine test report (Linux port of test.ps1, {VERSION})", ""] + facts + [""]
    for r in rows:
        if r["ok"]:
            ram = f", RAM {r['ram']:.1f} GB" if r.get("ram") else ""
            lng = f", long text of {r['long'][0]} tokens read at {r['long'][1]:.1f} tokens/s" if r.get("long") else ""
            if r["long_why"]:
                lng = f", long text FAILED, {r['long_why']}"
            used = f" ({r['before']} in use before it)" if r["before"] is not None else ""
            t.append(f"{r['name']}: writing {r['write']:.1f} tokens/s, reading {r['read']:.1f} tokens/s, card {r['card']} MiB{used}{ram}{lng}")
        else:
            t.append(f"{r['name']}: FAILED, {r['why']}")
        if r["note"]:
            t.append(f"  {r['note']}")
    if now:
        t.append(f"NOT FINISHED. The last thing it started: {now}")
    t.append("")
    for r in rows:
        t.append(f"--- {r['name']}: from its log")
        t += ["  " + l.strip()[:300] for l in r["log"]]
    t.append("")
    t.append("--- the first answers (our cache), to check the words are right")
    if rows and rows[0]["texts"]:
        t += [x.strip()[:400].replace("\n", " ") for x in rows[0]["texts"]]
    return hide_private("\n".join(t), folders) + "\n"


def main():
    sys.stdout.reconfigure(line_buffering=True)   # progress shows up even when redirected to a file
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--slots", type=int, default=0)
    ap.add_argument("--exe", default=str(Path(__file__).resolve().parents[2] / "build-icecore/bin/llama-server"))
    ap.add_argument("--out", default="report.txt")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--force", action="store_true", help="start even if there seems to be too little free RAM")
    ap.add_argument("--long", type=int, default=0, help="also read a long text of about this many tokens (like 10000)")
    a = ap.parse_args()
    model = os.path.abspath(a.model)   # not resolve(): a split part linked from the Hugging Face cache must keep its name
    if not Path(model).is_file():
        sys.exit("There is no such model file.")
    if not os.access(a.exe, os.X_OK):
        sys.exit(f"No llama-server at {a.exe}. Build it with experimental/build-linux.sh, or give it with --exe")
    mib = int(smi("memory.total") or 0)
    slots = a.slots or (256 if mib >= 31500 else 192 if mib >= 23500 else 128 if mib >= 15500 else
                        64 if mib >= 11000 else 32 if mib >= 7500 else 16)
    used = int(smi("memory.used") or 0)
    if mib and used > mib / 4:
        print(f"Other programs already use {used} of your card's {mib} MiB. Close them first if you can, or the speeds may not be right.")
    mem = Path("/proc/meminfo").read_text()
    total = int(re.search(r"MemTotal:\s+(\d+)", mem).group(1)) / 1024 ** 2
    avail = int(re.search(r"MemAvailable:\s+(\d+)", mem).group(1)) / 1024 ** 2
    # --load-mode none keeps the experts in the server's own RAM. With Qwen4-35B-A3B Q4_K_M (30.6 GiB) the server
    # took 19 to 20.7 GB in the testers' reports, about 2/3 of the file. With less free than that, a 16 GB laptop
    # filled its RAM and froze while loading, and the server never said why (issue #6).
    need = 0.65 * model_gib(model)
    if avail < need and not a.force:
        sys.exit(f"Only {avail:.1f} GB of RAM is free, and this model needs about {need:.0f} GB free for --load-mode none.\n"
                 "With less, loading can fill the RAM and freeze the PC. Close other programs and try again,\n"
                 "or start it with --force to try anyway.")
    cpu = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text()).group(1).strip()
    osname = re.search(r'PRETTY_NAME="([^"]+)"', Path("/etc/os-release").read_text()).group(1)
    facts = [f"Version:    icecore-engine {VERSION} (built from source)", f"Card:       {smi('name')}, {mib} MiB",
             f"Driver:     {smi('driver_version')}",
             f"PCIe:       gen {smi('pcie.link.gen.max')} x{smi('pcie.link.width.current')}",
             f"Processor:  {cpu}", f"RAM:        {total:.0f} GB, {avail:.0f} GB free before the test",
             f"System:     {osname}, kernel {os.uname().release}", f"Model:      {Path(model).name}",
             f"Slots:      {slots} experts a layer"]
    logdir = Path(a.out).resolve().parent / (Path(a.out).stem + "-logs")
    logdir.mkdir(parents=True, exist_ok=True)
    folders = {Path(model).parent, Path(model).resolve().parent, Path(a.exe).absolute().parent,
               Path(a.exe).resolve().parent, Path(__file__).resolve().parents[2], Path(a.out).resolve().parent}
    rows = []

    def save(now=""):
        text = report(facts, rows, folders, now)
        Path(a.out).write_text(text)
        return text

    def run(name, more, ours=False):
        save(name)   # as test.ps1: there is a report even if the PC stops during this one
        rows.append(measure(name, a.exe, model, more, ours, logdir, a.port, a.long))

    run(f"our cache, {slots} experts a layer", ["--moe-cache-nopause", str(slots)], True)
    size, same = rows[0]["size"], "the same"
    if size <= 0:
        size, same = 934 + 72.656 * slots, "about the same,"   # test.ps1's estimate for Qwen4-35B-A3B Q4_K_M
    run(f"llama.cpp's own cache, {same} {int(size)} MiB", ["--moe-cache-mib", str(int(size))])
    run("no cache, experts on the processor", [])
    add_card_notes(rows, mib)
    text = save()
    print("\n" + text)
    bad = sum(not r["ok"] or bool(r["long_why"]) for r in rows)
    sys.exit(2 if bad else 0)


if __name__ == "__main__":
    main()
