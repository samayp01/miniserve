import time
from collections import deque
from math import ceil
from weakref import WeakValueDictionary

import mlx.core as mx

from src.engine.model_runner import prefill_chunk, batched_decode
from src.cache.paged_cache import make_paged_cache
from src.cache.swap import NotEnoughBlocks, SwapStore
from src.engine.encode_cache import EncodeCache
from src.engine.scheduler import FifoScheduler

class Engine:
    def __init__(self, pools, adapter, max_batch=32, static=False, chunk_size=512, encode_budget=4, encode_cache_mb=1024, scheduler=None, swap_min_tokens=None, max_wait=None):
        self.adapter = adapter
        self.scheduler = scheduler or FifoScheduler()
        self.swap_min_tokens = swap_min_tokens
        self.swap = SwapStore() if swap_min_tokens is not None else None
        self.swaps = 0
        self.max_wait = max_wait
        self.expired = 0
        self.prefetch = deque()
        self.encode_budget = encode_budget
        self.encode_cache = EncodeCache(encode_cache_mb * 2**20)
        self.partial = {}
        self.media_data = WeakValueDictionary()
        self.waiting = deque()
        self.running = deque()
        self.pools = pools
        self.max_batch = max_batch
        self.static = static
        self.chunk_size = chunk_size
        self.block_size = pools[0].block_size
        self.capacity = pools[0].num_blocks
        self.preemptions = 0

    @property
    def busy(self):
        return bool(self.waiting or self.running or self.prefetch)

    def cancel_prefetch(self, item):
        if item in self.prefetch:
            self.prefetch.remove(item)
            if item.key is not None and item.encoded and not item.ready and self._needed(item.key):
                self.partial[item.key] = (item.embeds, item.encoded)

    def prefetch_media(self, items):
        queued = []
        for item in items:
            if item.key is None or self.encode_cache.peek(item.key) is not None:
                continue
            item.data = self.media_data.setdefault(item.key, item.data)
            self.prefetch.append(item)
            queued.append(item)
        return queued

    def check(self, req):
        if req.max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be at least 1, got {req.max_output_tokens}")
        needed = self._max_blocks_for(req)
        if needed > self.capacity:
            raise ValueError(
                f"request needs up to {needed} blocks ({len(req.prompt_tokens)} prompt "
                f"+ {req.max_output_tokens} output tokens) but the pool holds {self.capacity}"
            )

    def add_request(self, req):
        self.check(req)
        for item in req.media:
            if item.key is not None and item.data is not None:
                item.data = self.media_data.setdefault(item.key, item.data)
        self.waiting.append(req)

    def abort(self, req):
        if req in self.waiting:
            self.waiting.remove(req)
        if req in self.running:
            self.running.remove(req)
        if req.cache is not None:
            for c in req.cache:
                c.release()
            req.cache = None
        if req.swapped:
            self.swap.discard(f"req{req.id}")
            req.swapped = False
        self._stash(req)

    def _needed(self, key):
        items = [item for r in [*self.running, *self.waiting] for item in r.media] + list(self.prefetch)
        return any(item.key == key and not item.ready for item in items)

    def _stash(self, req):
        for item in req.media:
            if item.key is None or item.ready:
                continue
            if not self._needed(item.key):
                self.partial.pop(item.key, None)
            elif item.encoded:
                self.partial[item.key] = (item.embeds, item.encoded)

    def _free_blocks(self):
        reserved = sum(self._blocks_for(r) - len(r.cache[0].block_table)
                       for r in self.running if not r.prefilled)
        return len(self.pools[0].allocator.free) - reserved

    def _blocks_for(self, req):
        return ceil((len(req.prompt_tokens) + len(req.output_tokens)) / self.block_size)

    def _max_blocks_for(self, req):
        return ceil((len(req.prompt_tokens) + req.max_output_tokens) / self.block_size)

    def _blocks_needed(self, reqs):
        return sum(1 for r in reqs if r.cache[0].offset % self.block_size == 0)

    def _preempt(self, req):
        self.preemptions += 1
        if self.swap is not None and req.cache[0].offset >= self.swap_min_tokens:
            self.swap.save(f"req{req.id}", req.cache)
            req.swapped = True
            self.swaps += 1
        else:
            for c in req.cache:
                c.release()
            req.prefilled = False
            req.prefill_pos = 0
        req.cache = None
        self.running.remove(req)
        self.waiting.appendleft(req)

    def _record(self, req, token):
        if token == self.adapter.eos_token or len(req.output_tokens) >= req.max_output_tokens:
            req.mark_done()
        else:
            req.yield_token(token)

    def _lookup(self, req):
        for item in req.media:
            if item.key is None or item.ready or item.encoded:
                continue
            cached = self.encode_cache.get(item.key)
            if cached is not None:
                self._fill(item, cached)

    def _fill(self, item, embeds):
        item.embeds, item.encoded, item.data, item.hit = embeds, item.pieces, None, True

    def _encode(self):
        budget = self.encode_budget
        claimed = set()
        for req in self.scheduler.order(self.running, self):
            for item in req.media:
                budget = self._advance(item, budget, claimed)
        for item in list(self.prefetch):
            budget = self._advance(item, budget, claimed)
            if item.ready:
                self.prefetch.remove(item)

    def _advance(self, item, budget, claimed):
        if item.ready:
            return budget
        if item.key is not None:
            cached = self.encode_cache.peek(item.key)
            if cached is not None:
                self._fill(item, cached)
                return budget
            if item.key in claimed:
                return budget
            claimed.add(item.key)
            saved = self.partial.pop(item.key, None)
            if saved and saved[1] > item.encoded:
                item.embeds, item.encoded = saved
        if budget == 0:
            return budget
        end = min(item.pieces, item.encoded + budget)
        start = time.perf_counter()
        vectors = self.adapter.encode(item, item.encoded, end)
        mx.eval(vectors)
        self.scheduler.observe("piece", (time.perf_counter() - start) * 1000, end - item.encoded)
        item.embeds = vectors if item.embeds is None else mx.concatenate([item.embeds, vectors])
        budget -= end - item.encoded
        item.encoded = end
        if item.ready:
            item.data = None
            if item.key is not None:
                self.encode_cache.put(item.key, item.embeds)
        return budget

    def _expire(self):
        if self.max_wait is None:
            return
        now = time.time()
        for req in [r for r in self.waiting if r.admitted_time is None and now - r.arrival_time > self.max_wait]:
            self.abort(req)
            req.error = f"timed out after waiting {self.max_wait:g}s for a slot"
            self.expired += 1

    def step(self):
        self._expire()
        if not (self.static and self.running):
            free = self._free_blocks()
            for req in self.scheduler.order(self.waiting, self):
                if len(self.running) >= self.max_batch or self._blocks_for(req) > free:
                    break
                req.cache = make_paged_cache(self.pools)
                if req.swapped:
                    try:
                        self.swap.load(f"req{req.id}", req.cache)
                    except NotEnoughBlocks:
                        req.cache = None
                        break
                    req.swapped = False
                self.waiting.remove(req)
                req.mark_admitted()
                self._lookup(req)
                self.running.append(req)
                free -= self._blocks_for(req)

        self._encode()
        ready = [r for r in self.running if r.media_ready]
        for req in ready:
            req.mark_encoded()
        prefilling = self.scheduler.order([r for r in ready if not r.prefilled], self)
        decoding = [r for r in self.running if r.prefilled and not r.done]

        budget = self.chunk_size
        for req in prefilling:
            if budget <= 0:
                break
            start = time.perf_counter()
            token, used = prefill_chunk(req, budget, self.adapter)
            self.scheduler.observe("token", (time.perf_counter() - start) * 1000, used)
            self._record(req, token)
            budget -= used

        while decoding and self._blocks_needed(decoding) > self._free_blocks():
            self._preempt(decoding.pop())

        if decoding:
            for req, token in zip(decoding, batched_decode(decoding, self.adapter)):
                self._record(req, token)

        finished = [r for r in self.running if r.done]
        self.running = deque(r for r in self.running if not r.done)
        for req in finished:
            for c in req.cache:
                c.release()

    def run(self):
        while self.busy:
            self.step()
