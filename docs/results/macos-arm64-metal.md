# The v0.5.0 Metal worker on an M4 Pro MacBook Pro

Measured 2026-12-17. I installed the released v0.5.0 `macos-arm64-metal`
bundle with `worker fetch` on my MacBook Pro and ran Gemma 4 E4B and 26B-A4B
through `/v1/decisions`. Both models answered Choice, Score and Noul with every
layer on the Metal GPU and zero generated tokens. For comparison, I ran the
same measurement script on the RTX 5090 that the other pages in
`docs/results/` use, with the released v0.5.0 `cuda13` bundle and the same two
GGUF files.

On this Mac a warm single-question request took 233 to 348 ms. That is 10.6 to
14.9 times the RTX 5090's time for the same request, and 13.8 to 18.5 times for
a 1,400-token prompt. The first start on the Mac took 18.2 s, against 4.5 s for
the first E4B start on the RTX 5090. After that, startup took 3.4 s for E4B and
7.8 to 8.3 s for 26B-A4B, which is faster than on the RTX 5090. Accuracy on the
1,286 use-case questions came within one question of the RTX 5090 for each
model.

## Result

Medians, with the interquartile range in brackets:

| Measure | E4B, M4 Pro | E4B, RTX 5090 | 26B-A4B, M4 Pro | 26B-A4B, RTX 5090 |
| --- | ---: | ---: | ---: | ---: |
| Warm request, one Choice question | 287.9 ms [285.2–290.2] | 19.9 ms [18.9–22.2] | 348.1 ms [327.3–356.8] | 32.9 ms [32.0–34.4] |
| Warm request, one Score question | 286.3 ms [283.4–288.1] | 19.3 ms [18.0–20.8] | 336.8 ms [317.1–346.7] | 29.6 ms [28.4–31.7] |
| Warm request, one Noul question | 233.0 ms [231.1–234.9] | 20.1 ms [18.9–21.8] | 330.5 ms [311.9–338.3] | 29.7 ms [27.9–31.7] |
| Warm request, `hello.json` (three questions) | 805.0 ms [797.5–810.5] | 54.3 ms [51.4–58.6] | 1,008.4 ms [945.1–1,037.3] | 87.9 ms [86.0–90.9] |
| Warm request, one Choice over a 1,400-token prompt | 2,590.2 ms [2,564.2–2,610.4] | 140.1 ms [134.2–149.5] | 2,933.1 ms [2,756.8–2,973.5] | 212.2 ms [207.6–220.1] |
| Launch to first answer, model file in the page cache | 3.41 s | 4.06 s | 7.83 s | 11.46 s |
| Launch to first answer, model file evicted | 3.54 s | 4.43 s | 8.29 s | 17.00 s |
| Use-case questions correct, of 1,286 | 1,129 (87.8%) | 1,130 (87.9%) | 1,192 (92.7%) | 1,193 (92.8%) |
| Use-case request latency, median | 1,623.9 ms | 100.5 ms | 1,845.9 ms | 158.1 ms |
| Use-case request latency, p95 | 5,456.4 ms | 266.9 ms | 5,989.3 ms | 423.2 ms |

Each warm row has 100 requests per model and machine, and every repeat of a
request returned the same answer. The warm p95 values are in the per-model
tables below.

## Memory on the Mac

| Measure | E4B | 26B-A4B |
| --- | ---: | ---: |
| Model weights in Metal buffers (`MTL0_Mapped`) | 4,873.7 MiB | 16,207.8 MiB |
| Model weights kept on the CPU side (`CPU_Mapped`) | 2,288.0 MiB | 748.0 MiB |
| Metal KV cache | 112.0 MiB | 440.0 MiB |
| Metal compute buffer | 293.5 MiB | 268.3 MiB |
| Worker resident size, warm | 5.47 GB | 17.68 GB |
| Worker physical footprint, warm | 0.40 GB | 0.73 GB |
| Rise in system wired memory, idle to loaded | 4.51 GB | 18.19 GB |
| Rise in GPU memory in use (`IOAccelerator`), idle to loaded | 4.23 GB | 18.22 GB |

From these figures I would leave about 6 GiB free for E4B and 18 GiB for
26B-A4B, with `--gpu` at the default 2048-token context. That is an estimate
from one machine that started each run with more than 32 GiB available, not a
tested minimum. Without `--gpu` the E4B worker's resident size was 8.5 GB.

The worker maps the GGUF and llama.cpp hands the mapping to Metal without
copying it, so the weights stay file-backed pages. Each of the figures above
counts them differently:

- Physical footprint is what Activity Monitor shows as Memory. It leaves out
  file-backed pages, so it misses almost all of the model.
- Resident size counts the mapped file pages the worker has touched, which is
  close to the whole model.
- The wired and `IOAccelerator` rises are system-wide, taken from `vm_stat` and
  `ioreg` before and after loading. For 26B-A4B they come within 3% of the
  Metal buffer sizes in the worker log. For E4B they are about 20% below them,
  and I have not found out why.
- The two mapped weight buffers are views of the same file mapping, which is
  why together they exceed the size of the file.

The Python API process that owns the worker adds 55 MB of resident memory.
Metal reported a `recommendedMaxWorkingSetSize` of 40,200.9 MB on this 48 GB
Mac. I did not test a Mac with less memory, so the smallest Mac that runs
26B-A4B is still unknown.

## Machine and software

- MacBook Pro `Mac16,8`, Apple M4 Pro, 12 CPU cores (8 performance, 4
  efficiency), 16 GPU cores, 48 GB of unified memory, internal SSD. macOS 27.3
  (build 26C62).
- On AC power with the battery charged, low power mode off, and `caffeinate`
  keeping the Mac awake. macOS recorded no thermal or performance warning, and
  swap stayed at 0 for every run.
- My usual apps stayed open: Google Chrome, Microsoft Outlook, ChatGPT,
  1Password, Preview, Finder, Ghostty, T3 Code and Activity Monitor. The
  1-minute load average ranged from 0.2 to 5.8 between runs.
- The worker was `unridden-worker-0.5.0-macos-arm64-metal.tar.gz` (3,848,346
  bytes, sha256
  `ed5a224f8988000781dfe55309e1c9d92ff96d5fb3c4555bde1865574fefb684`),
  installed by
  `uv run python -m unridden.api.cli worker fetch --version 0.5.0 --output build/api-worker`
  without `--flavor`. Fetch chose `metal` by itself, matched `SHA256SUMS`, and
  verified the GitHub build attestation. The manifest records platform
  `macos-arm64`, backend `metal`, deployment target 14.0, and llama.cpp
  `v0.4.1` (`b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`). Its executable sha256
  is `ddffdeb208f1a8cf5672d1d394c28ebe15971b1645f2036969c417dae57b3f18`.
- The source tree was the `v0.5.0` tag (`ecfe1a4`), run with CPython 3.12.13
  from uv.
- The models were downloaded from the repositories the README names, and both
  hashes were checked:
  - `gemma-4-E4B-it-UD-Q4_K_XL.gguf`, 5,126,306,944 bytes, sha256
    `3cf61de12daa015ee0f7b68e7b7c541405bf220e1e942bad8b47cab827d7df80`
  - `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, 17,010,980,576 bytes, sha256
    `ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c`

The worker log confirms that the model ran on the GPU. It names the device as
`MTL0 (Apple M4 Pro)` and reports `offloaded 43/43 layers to GPU` for E4B and
`offloaded 31/31 layers to GPU` for 26B-A4B. The KV cache and compute buffers
were on `MTL0` too.

The RTX 5090 comparison ran the same day on my Ubuntu 26.10 desktop (AMD
Ryzen 7 9700X, Linux 7.3, NVIDIA driver 620.73.04). The worker was
`unridden-worker-0.5.0-linux-x64-cuda13.tar.gz` (sha256
`3338d6b7a8c5db8b82a9cc957e45539fc30b0e6f1cd2e620cbe69b89319ffdb1`), fetched
with `worker fetch`, which unpacks a download only after it matches the
release `SHA256SUMS`. I did not keep the fetch output, so there is no record of
the attestation check on the desktop. The unpacked executable's sha256 is
`ab82d955c2b33b3fb3649e329bf702ac531b0e32b44e4fbf285b6d1c88723959`. I hashed
both GGUF files on the desktop, and they had the same sha256 values as on the
Mac. `nvidia-smi` showed 3,609 MiB of the card in use before the E4B run and
3,297 MiB before the use-case suites. The use-case medians here are lower
than the 141.7 ms and 201.7 ms in the
[September comparison](gemma4-e4b-vs-26b-usecases.md), which used an earlier
native build of the worker.

## Method

One Python driver, itself started with `uv run`, launched
`python -m unridden.api.cli serve --gpu --model-path <gguf> --port 18090
--log-level debug` as a child process with the same interpreter, and talked to
it over HTTP on loopback. This is the documented `serve` command, with debug
logging so that the worker's offload and buffer lines reach the log. The
server otherwise ran with its defaults: context 2048, batch and ubatch 256, 8
threads, sequential evaluation and shared-prefix reuse. Diagnostics stayed off
for the latency runs, so these are plain `/v1/decisions` requests.

- **Launch to first answer** runs from just before the server process starts
  to the end of the response to its first request, which is `hello.json`. It
  does not include `uv`'s own start-up. The span covers Python start-up, the
  API re-hashing the worker, its runtime libraries and the whole model, the
  model load, and one request. Each model had one first start and then ten
  more, five with the model file left in the page cache and five with it
  evicted just before launch. Eviction used `msync(MS_INVALIDATE)` on a
  mapping of the file on macOS and
  `posix_fadvise(POSIX_FADV_DONTNEED)` on Linux, with `mincore` confirming
  whether the pages were resident. The startup hash reads the whole file
  first, so an evicted start pays for one sequential read of the file and the
  load after it finds the pages cached. The table groups starts by the
  residency that `mincore` measured, which moves one E4B start labelled as
  cached on the Mac into the evicted group.
- **Warm request** means a request to a server that has already answered ten,
  timed by the client from send to complete response. The ordinary worker
  keeps nothing between requests, so a warm request recomputes its whole
  prompt and saves only load and first-request costs. There were five request
  shapes, all built from `hello.json`: each of its three questions alone, all
  three together, and the Choice question over a state padded to 1,400 input
  tokens. One round sends each shape once, and there were 100 rounds.
- **Memory** came from `proc_pid_rusage` for the worker's resident size and
  physical footprint, sampled once per round. I also read `footprint` and
  `vmmap -summary` once while the model was loaded, read `vm_stat` and the
  `IOAccelerator` statistics from `ioreg` before and after loading, and took
  the buffer sizes from the worker's own log. None of this needed sudo.
- **Use-case suites** were run with `scripts/unridden/run_usecase_suites.py` on
  the seven frozen suites, with the released worker and each model. That
  script calls the service in-process with diagnostics on, so its latencies
  are not comparable with the HTTP rows above.

`scripts/unridden/validate_api_v1.py` does not run at v0.5.0 on either
platform. It stops before loading the model, at its check of the frozen
fixture hash, because `unridden/examples/api-v1-cases.json` changed on
2026-09-22 and the expected hash in the script did not. After that it would
fail on macOS at its `/proc/<pid>/exe` check, since macOS has no `/proc`.
`run_usecase_suites.py` ran on macOS unchanged.

## Startup on the Mac

| Start | Model | `/health` ready | First request | Launch to first answer |
| --- | --- | ---: | ---: | ---: |
| First on this Mac, file in the page cache | E4B | 16.90 s | 1,291.1 ms | 18.23 s |
| File in the page cache, n=4 | E4B | 2.54 s | 826.3 ms | 3.41 s (3.37–3.50) |
| File evicted, n=6 | E4B | 2.67 s | 810.8 ms | 3.54 s (3.44–3.69) |
| First for this model, file evicted | 26B-A4B | 7.61 s | 1,406.8 ms | 9.05 s |
| File in the page cache, n=5 | 26B-A4B | 6.88 s | 923.1 ms | 7.83 s (7.80–7.93) |
| File evicted, n=5 | 26B-A4B | 7.34 s | 919.6 ms | 8.29 s (8.27–8.59) |

The ranges in brackets are minimum to maximum. The first start of the worker on
this Mac took about 14 s longer than the starts that followed, and the first
26B-A4B start, which came later, took only about 0.8 s longer. That fits
ADR 0013's note that Metal compiles its kernels on the worker's first start on
each machine, though I did not measure the compile on its own. On the RTX 5090
the evicted 26B-A4B starts took 5.5 s longer than the cached ones. On the Mac
the difference was 0.5 s.

## Warm latency in full

| Request | Input tokens | M4 Pro median | M4 Pro p95 | RTX 5090 median | RTX 5090 p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E4B, one Choice | 147 | 287.9 ms | 294.8 ms | 19.9 ms | 27.2 ms |
| E4B, one Score | 132 | 286.3 ms | 294.7 ms | 19.3 ms | 24.3 ms |
| E4B, one Noul | 126 | 233.0 ms | 240.1 ms | 20.1 ms | 25.9 ms |
| E4B, three questions | 405 | 805.0 ms | 829.2 ms | 54.3 ms | 67.3 ms |
| E4B, 1,400-token Choice | 1,400 | 2,590.2 ms | 2,640.3 ms | 140.1 ms | 164.6 ms |
| 26B-A4B, one Choice | 151 | 348.1 ms | 371.5 ms | 32.9 ms | 39.7 ms |
| 26B-A4B, one Score | 136 | 336.8 ms | 359.1 ms | 29.6 ms | 35.9 ms |
| 26B-A4B, one Noul | 130 | 330.5 ms | 352.6 ms | 29.7 ms | 35.9 ms |
| 26B-A4B, three questions | 417 | 1,008.4 ms | 1,064.7 ms | 87.9 ms | 103.2 ms |
| 26B-A4B, 1,400-token Choice | 1,404 | 2,933.1 ms | 3,071.4 ms | 212.2 ms | 232.2 ms |

The two models tokenize the same request differently, which is why their input
token counts differ.

## Without `--gpu`

The Metal bundle runs on the CPU unless the server gets `--gpu`. For a short
control I served E4B on the Mac without the flag. Its log reported
`offloaded 0/43 layers to GPU`, with the model, KV cache and compute buffers on
the CPU. Over ten rounds, one Choice question took 892.0 ms, the three-question
request 2,463.1 ms and the 1,400-token request 8,789.3 ms, about three times
the Metal times. The physical footprint grew to 3.4 GB, because llama.cpp
repacks the weights for the CPU in a 2,761 MiB buffer.

## Power

The Mac's own power telemetry (`PowerTelemetryData` from `ioreg`) reported
47.7 to 49.0 W of system input while 26B-A4B was answering warm requests, and
5.4 to 5.9 W at idle a minute after the last run. Those figures cover the
whole laptop, including the display and the open apps. Each set has six
readings 10 s apart, and the telemetry updated slowly, so five readings in
each set repeat a value. I did not measure the RTX 5090's power, so this page
makes no claim about energy per answer.

## Limits

- This is one Mac, one session and 100 rounds per request shape. The
  interquartile ranges are tight, but I have not repeated the runs on another
  day or on another Mac.
- Other apps were open throughout, as they would be on a working laptop. The
  26B-A4B warm rows have a wider spread than the E4B rows, and some of it may
  come from that background load.
- The E4B and 26B-A4B answers on the Mac are not bit-identical to the RTX 5090
  answers. The suite totals differ by one question per model, and individual
  suites differ by up to three. The determinism claim holds per configuration,
  as [ADR 0005](../decisions/0005-relocatable-prebuilt-worker-bundles.md) says.
- The use-case suites are the project's own authored cases, not a public
  benchmark. See the [matched comparison](gemma4-e4b-vs-26b-usecases.md) for
  their limits.
- Snapshots (`/v2`) and the application gateway need the snapshot worker,
  which has no macOS bundle, so nothing here covers them.
- The raw per-request latencies and the run records are in the measurement
  thread's report. They are not distributed with this source tree.
