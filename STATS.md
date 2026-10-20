- Model: mlx-community/Llama-3.2-1B-Instruct-4bit
- Hardware: M4 Max, 36GB unified memory
- mlx-lm version: 0.31.3


### v0.7.0 Backpressure and Stream Intake on SmolVLM-500M

```
  16 streams, 30 fps cameras sampled at 10 fps, 256 px frames, 30-frame window, a question every 5 s per stream
                                  HTTP per frame   WebSocket   WebSocket, 60 s   + re-prepare only missing
  frames sent / s (target 480)          221            480            480                 480
  frame send p50 / p99              17.3 / 42.6 s    0 / 0 ms       0 / 0 ms            0 / 0 ms
  frames kept / dropped per s        21.0 / 0.1     19.8 / 1.7     16.1 / 16.7          23.1 / 1.7
  question ttft p50                    13.1 s          1.7 s          2.4 s               2.8 s
  questions re-preparing frames          -              -           40 (30 each)         14 (1 each)
  server peak RSS                     1598 MB        2930 MB        4358 MB             1846 MB
  failed connections                      0              0              0                   0
```

Sending each stream's frames over one WebSocket that keeps only the newest unprocessed frame, with the engine stepping on its own thread, let all 16 cameras send at full rate and cut question TTFT from 13s to under 3s, while the engine's own ceiling stayed near 20-23 kept frames/s and streams lowered their sample rate to match. The remaining memory spikes came from questions re-preparing their whole 30-frame window after one frame was evicted from the encode cache. Re-preparing only the missing frames cut peak RSS from 4.4 to 1.8 GB and dropped frames from 16.7 to 1.7 per second.


### v0.6.0 Streaming Video on SmolVLM-500M

```
  3 streams, 10 fps cameras sampled at 1 fps, 30-frame window, 120 s
                                     re-prepare frames     cached frame keys
  question ttft p50 / max              2032 / 2238 ms        668 /  873 ms
  server peak RSS, first -> last third 3521 -> 3673 MB      1458 -> 1458 MB
  encode cache (64 MB budget)            18 -> 45 MB          18 -> 45 MB
  frames kept / skipped / dropped      437 / 4213 / 0        440 / 4210 / 0
  encode backlog, waiting queue           0, 0                  0, 0
```

Sampling each stream at 1 fps into a 30-frame window, encoding frames in the background as they arrive and building each question from the cached frame vectors keeps every server-side queue at zero and process memory flat, with only the encode cache growing toward its fixed budget. Skipping the pixel work for already-cached frames cut question TTFT 3x and peak memory by 2.2 GB. With 8 cameras at 30 fps, clients could no longer connect (one HTTP request per frame, parsed on the event loop that also runs the engine, tops out near 77 frames/s).


### v0.5.0 Swapping Preempted KV to SSD

```
  one request, Llama-3.2-1B       16      256     1024     4096     8192 tokens
  recompute (prefill)           10ms     64ms    255ms    1.1 s    2.6 s
  swap out + in                  1ms      6ms     11ms     42ms    113ms

  mixed @ 16 qps, max_batch 128     tok/s            ttft_p50         running   preemptions
  KV pool                       recompute  swap   recompute  swap
  512 blocks (8k slots)            299     331     15.5 s   12.6 s     29-37        25
  1024 blocks (16k, avg of 2)      330     350     12.0 s   10.4 s     51-58     13-19
  2048 blocks (33k)                360     394      5.7 s    6.1 s     84-88     13-17
  4096 blocks (65k)                384     389      4.9 s    4.8 s        85         0
```

With the OS file cache bypassed the SSD moves ~10 GB/s, so swapping a preempted request's KV out and back is 10-26x faster than recomputing it at every length from 16 to 8192 tokens, and there is no crossover where recompute provides performance gains over simply reading from disk on this machine. 512 to 4096 blocks lets ~85 instead of ~33 requests run at once and cuts median TTFT 3x, while swapping instead of recomputing adds 6-11% throughput wherever requests get preempted (about what doubling the pool gives) and nothing once they don't.


### v0.4.0 Cost and Age Based Scheduling on SmolVLM-500M

```
  8 qps, image spec, 50% repeats     ttft p50 text / hit / miss    worst case text / hit / miss
  fifo                                 2982 / 1369 / 4174 ms          8.8 /  9.0 / 10.2 s
  priority, age weight 0               1099 / 1483 / 9557 ms          8.3 / 15.7 / 20.5 s
  priority, age weight 1               2875 / 1425 / 4686 ms          8.2 /  7.6 /  9.6 s
  priority, age weight 10              3013 / 1617 / 3865 ms          8.4 /  8.3 /  9.1 s
```

Ranking requests by estimated remaining work with no aging gets text 2.7x faster than FIFO but starves image requests, whose worst-case TTFT doubles to 15-20 s. With an age weight of 1 or more, multi-second waits outweigh any request's work and the scheduler behaves like FIFO.


### v0.3.1 Encoder Output Cache on SmolVLM-500M

```
  16 qps, image spec       hit rate          ttft_p50            itl_p99
  repeated images      cache  +coalesce   cache  +coalesce   cache  +coalesce
        0%               0%      0%       5359     5151       621      486
       37%              26%     37%       3924     3308       768      522
       95%              84%     95%       2272     1472       496      394

  4 qps, 0% -> 89% repeated: ttft_p50 836 -> 168ms, text-only ttft_p50 641 -> 86ms
```

Caching encoder output by media content cuts median TTFT 5x at 4 QPS and 3.5x at 16 QPS, and text requests gain as much because they stop queueing behind encode work. the cache peaks at 84 MB (~2 MB per image). Coalescing identical in-flight misses leads to cache hits for every repeat and cuts a further 16-35% at 16 QPS, against run-to-run noise of ~5-10% on p50 and ~20% on p99 (the 0% rows).


### v0.3.0 Image Requests on SmolVLM-500M

```
                              mixed   mixed + 25% images
  itl_p99 @ 1 qps              17ms        124ms
  tpot_p50 @ 4 qps             39ms        127ms
  short-prompt ttft @ 4 qps   184ms       1200ms

  one image request @ 1 qps: ttft 713ms = ~190ms decode + prepare, 383ms encode, 129ms prefill
```

Each 512px image is 1088 tokens over 17 views, encoded 4 views per step; that encoding, plus ~190ms of decoding and tiling in the request handler that blocks the engine loop, raises everyone's p99 inter-token latency 7x even at 1 QPS. Under load the encoder becomes the bottleneck (image requests wait ~5s to be encoded at 16+ QPS while holding batch slots), and tok/s is left out because image answers average only 6 tokens.


### v0.2.1 Short vs Mixed-Length Prompts

```
                 tok/s @ 32 qps       itl_p99 @ 4 qps
               legacy    mixed      legacy    mixed
   miniserve      885      362        28ms    231ms
      mlx-lm      840      298        15ms    293ms
  vllm-metal      588      417        38ms    291ms
```

Adding long prompts (`mixed`: 15% at 700-1500 tokens) cuts throughput by 29-65% and raises p99 inter-token latency 8-20x on every server, because long prefill chunks stall the decode batch. Miniserve's queueing is caused by `max_batch=32`, not memory (the KV pool is at most 26% used).


### Benchmarking Redo: Chunked Prefill & Seeded benchmark for consistent testing

Method: Sweeping request rate (QPS 1-32) against three servers on same hardware, while recording TTFT/ITL/latency percentiles (capped max_tokens=128, 64 reqs/level)

Uses seeding for randomizing the prompt lengths passed into the servers to test with more consistent inputs and reproducible results.

#### Miniserve:
```
  qps    tok/s   ttft_p50   ttft_p99   itl_p50   lat_p50   lat_p99
    1       95       61ms      121ms     3.5ms     492ms     680ms
    2      190       56ms      116ms     4.0ms     509ms     770ms
    4      375       52ms      109ms     5.2ms     606ms    1175ms
    8      622      134ms     1183ms    20.0ms    2190ms    3896ms
   16      649     2147ms     4787ms    23.1ms    4454ms    6506ms
   32      652     2809ms     7350ms    23.8ms    5550ms    8123ms
```

#### MLX-LM:
```
  qps    tok/s   ttft_p50   ttft_p99   itl_p50   lat_p50   lat_p99
    1       96       66ms      490ms     3.0ms     442ms     885ms
    2      191      129ms      511ms     3.1ms     445ms     944ms
    4      373      341ms      723ms     3.8ms     677ms    1612ms
    8      667      429ms     1011ms    13.6ms    1673ms    3083ms
   16      877     1252ms     2260ms    22.5ms    3927ms    4613ms
   32      926     2892ms     3771ms    17.0ms    4625ms    5639ms
```

#### vLLM-Metal
```
  qps    tok/s   ttft_p50   ttft_p99   itl_p50   lat_p50   lat_p99
    1       95       38ms      355ms     8.2ms     938ms    1779ms
    2      187       42ms      286ms    11.1ms    1359ms    2560ms
    4      337       62ms      104ms    24.0ms    2547ms    3900ms
    8      503      108ms      198ms    46.6ms    5287ms    6679ms
   16      540      154ms      317ms    71.9ms    8518ms    9406ms
   32      576      152ms      311ms    78.4ms    9441ms   10145ms
```

The numbers indicate the different architectural decisions made by each of the servers. Miniserve has a lean scheduler with very minimal overhead so its able to handle a low concurrency load until 8 QPS. MLX-LM uses stronger batching logic which helps out at larger QPS at a higher overhead cost which shows at a factor of 4-6x on p99 at lower QPS. vLLM-metal gives prefill high priority so the TTFT is especially low, but likely starves decode across the board.

Miniserve keeps the p50 inter-token latency at ~23ms while TTFT climbs sharply after 8 QPS, indicating that in-flight requests keep decoding at full speed while new requests queue outside the batch.


### Benchmarking Miniserve vs vLLM-Metal vs MLX-LM

Method: Sweeping request rate (QPS 1-32) against three servers on same hardware, while recording TTFT/ITL/latency percentiles (capped max_tokens=128, 64 reqs/level)

#### Miniserve:
```
  qps    tok/s   ttft_p50   ttft_p99   itl_p50   lat_p50   lat_p99
    1       99       79ms      137ms     3.6ms     518ms     696ms
    2      200       64ms      115ms     3.9ms     502ms     698ms
    4      413       59ms      124ms     6.6ms     619ms    1285ms
    8      644      726ms     1224ms    23.1ms    3062ms    3926ms
   16      638     2365ms     4610ms    24.1ms    4431ms    6292ms
   32      650     2757ms     6607ms    23.6ms    5477ms    7634ms
```

#### MLX-LM:
```
  qps    tok/s   ttft_p50   ttft_p99   itl_p50   lat_p50   lat_p99
    1      116       91ms      501ms     3.2ms     485ms     825ms
    2      199      159ms      525ms     3.2ms     479ms     979ms
    4      408      363ms      638ms     3.8ms     745ms    1457ms
    8      785      624ms     1221ms    21.0ms    2964ms    4054ms
   16      848     1680ms     2139ms    18.3ms    3763ms    4988ms
   32      880     2520ms     3595ms    17.9ms    4517ms    5290ms
```

#### vLLM-Metal
```
  qps    tok/s   ttft_p50   ttft_p99   itl_p50   lat_p50   lat_p99
    1       98       44ms      370ms     7.3ms     782ms    1273ms
    2      120       39ms       83ms     7.3ms     792ms    1792ms
    4      391       76ms       96ms    28.7ms    3452ms    3873ms
    8      540      112ms      195ms    46.0ms    5111ms    6475ms
   16      564      138ms      230ms    55.5ms    6364ms    7448ms
   32      587      158ms      312ms    74.9ms    9385ms    9800ms
```

All three servers demonstrate the scaling curve we'd expect with GPU becoming the bottleneck at higher concurrent requests. Miniserve reaches ~650 tok/s at 16-32 concurrent requests on Apple Silicon, compared with ~880 tok/s for MLX-LM and ~587 tok/s for vLLM-Metal under the same workload. Miniserve's single-request decode latency is within range of reference implementations, while its high-concurrency throughput indicates remaining overhead in batched execution.


### v0.1.6 Continuous Batching

Method: 16 requests (1 long ~96 tokens per 3 short ~8 tokens), max_batch=4. static = drain the batch fully before refilling; continuous = admit waiting requests into freed slots each decode step.

```
       mode    wall     tok/s   ttft_p50   ttft_p99
     static   2.19s     181.1      1.30s      1.84s
 continuous   1.05s     378.5      0.31s      1.01s
```

Continuous batching admits requests into freed slots every step instead of waiting for the full batch to drain, so a slow request no longer blocks the queue behind it. The result is a 2x improvement on throughput stemming from fewer decode steps and consequently a better amortization of the weight-loading overhead.


### v0.1.5 Paged KV Cache Blocks

Method: increasing number of prompts passed in batch and measure the throughput vs latency

```
pool: 128 blocks x 16 = 2048 tokens/layer,  mix=[8, 16, 32, 128]
              max concurrent
       paged              43
  contiguous              16   (each reserves max_len=128)
-> paged holds 2.7x more sequences in the same memory
```

Each sequence's KV pairs now are broken into fixed size blocks allocated within a shared pool, so only ceil(len/16) blocks are used instead of reserving worst-case length. The scattered blocks are gathered back to contiguous for the attention kernel (still using builtin), so this still incurs a compute cost.


### v0.1.4 Static Batching and mask padded tokens

Method: mixed-length workload paged into a shared block pool via the real
cache until the allocator OOMs; contiguous baseline reserves max_len per sequence

```
 batch   agg_tok/s   ms/step
     1       320.4      3.12
     2       636.8      3.14
     4       917.2      4.36
     8      1045.0      7.66
    16      1442.1     11.10

            lengths   real    pad  waste%  prefill_ms  wasted_ms
  [64, 64, 64, 64]    256      0     0.0        61.3        0.0
  [16, 48, 80, 112]   256    192    42.9       108.0       46.3
    [8, 8, 8, 488]    512   1440    73.8       488.9      360.7
```

With static batching, the engine now processes the prefill/decode loop of one or many prompts in one pass. The first table indicates the number of prompts passed in a batch and how the aggregate token throughput scales linearly at small batch sizes but begins to taper as compute becomes the bottleneck.

Prefill computes the full `N * max_len` prompt rectangle, so every row's runtime is scaled to that of the longest prompt. This was implemented as more of an exercise to benchmark the later implementation against, but the second table indicates that batches with more uneven prompt lengths suffer from more wasted runtime. The lopsided batch (row 3) is 74% padding, with ~361ms of the total ~489ms prefill runtime wasted.


### v0.1.2 Custom KV Cache and memory benchmarks

Method: For memory, 2048 tokens sampled every 256, greedy

```
prompt_tok  prefill_ms   ttft_ms   ms/tok  decode_tok/s  prefill_tok/s
        64        16.5      16.6     3.05         328.1         3889.4
       256        59.2      59.4     3.12         320.7         4326.6
      1024       233.5     233.9     3.50         285.8         4385.2
      4096      1075.1    1150.2     4.59         217.9         3809.9

  tokens   active_MB  concat_gap_MB
     256       704.4            8.7
     512       712.8           16.0
     768       721.2           24.2
    1024       729.6           37.0
    1280       738.0           44.6
    1536       746.4           52.5
    1792       754.8           59.6
    2048       763.1           71.7

bytes/token: 32,768 (predicted 32,768)
ceiling: 898,908 tokens in 30.2GB working set
```

The numbers with the custom KV Cache seem in-line with the previous runtime benchmarks, which is expected since the mx arrays are now manually managed, but in a similar way, as previously done by mlx's native `make_prompt_cache`.

The active_MB column climbs linearly, where every 256-token step adds ~8.4 MB. At 2048 tokens the cache is ~67 MB, and the gap is 71.7 MB which points toward the KV cache concatenation temporarily holding onto a second full copy of the cache. Although the steady-state ceiling is noted to be ~898k tokens, the concat function's double buffer means that this would OOM when 2*cache_size fills the working set, so continuing naively would halve the amount of usable, working memory.


### v0.1.1 Naive prefill & decode

Method: 1 warmup, median of 5 reps, 128 tokens generated, greedy (argmax)

```
prompt_tok  prefill_ms   ms/tok  prefill/tok
        64        16.7     3.00        0.261
       256        59.2     3.04        0.231
      1024       233.2     3.13        0.228
      4096      1029.0     3.55        0.251
```

The prefill latency is dominated by overhead at shorter prompt lengths but is ~10% above a linear growth rate at higher prompt lengths which may be a sign of the quadratic attention term

The decode latency grew ~18% which can be attributed to the attention scan over the growing KV cache

Over a 64x increase in prompt length, prefill latency grew ~62x while decode only grew ~1.2x, so prefill is scaling with prompt length and decode is roughly flat per token