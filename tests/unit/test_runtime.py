import asyncio
import threading
import time

import numpy as np
import pytest

from tests.llama import llama, tokenizer
from src.engine.request import Media, Request
from tests.unit.fakes import FakeAdapter
from src.api.runtime import GenerationError, MiniserveRuntime, ServerBusy, StreamDetokenizer, _stats

PARTY = [9468, 236, 231]
ROCKET_WAVE = [9468, 248, 222, 9468, 234, 232]


def test_detokenizer_holds_back_partial_multibyte():
    detok = StreamDetokenizer(tokenizer)
    assert [detok.add(t) for t in PARTY] == ["", "", "\U0001F389"]


def test_detokenizer_emits_each_character_as_it_completes():
    detok = StreamDetokenizer(tokenizer)
    assert [detok.add(t) for t in ROCKET_WAVE] == ["", "", "\U0001F680", "", "", "\U0001F30A"]


def test_detokenizer_flush_returns_trailing_partial():
    detok = StreamDetokenizer(tokenizer)
    for t in PARTY[:2]:
        detok.add(t)
    assert detok.flush() == "�"


def test_detokenizer_concatenation_matches_full_decode():
    detok = StreamDetokenizer(tokenizer)
    ids = tokenizer.encode("The capital of France is Paris \U0001F680", add_special_tokens=False)
    streamed = "".join(detok.add(t) for t in ids) + detok.flush()
    assert streamed == tokenizer.decode(ids, clean_up_tokenization_spaces=False)


def _runtime(**kwargs):
    return MiniserveRuntime(llama, num_blocks=64, **kwargs)


def test_submit_rejects_oversized_request():
    runtime = MiniserveRuntime(llama, num_blocks=4, block_size=16)
    with pytest.raises(ValueError):
        runtime.submit("What is the capital of France?", max_tokens=128)
    assert runtime.streams == []


def test_streams_text_then_stats():
    async def go():
        runtime = _runtime()
        async with runtime.running():
            stream = runtime.submit("What is the capital of France?", max_tokens=16)
            text = "".join([delta async for delta in stream])
        return runtime, text, stream.stats

    runtime, text, stats = asyncio.run(go())
    assert text.strip()
    assert 0 < stats["tokens"] <= 16
    assert stats["ttft_ms"] is not None
    assert stats["latency_ms"] >= stats["ttft_ms"]
    assert runtime.streams == []


def test_concurrent_streams_stay_separate():
    async def go():
        runtime = _runtime()
        async with runtime.running():
            streams = [runtime.submit(p, max_tokens=12) for p in
                       ("What is 2 + 2?", "Who wrote Hamlet?", "Name a primary color.")]
            return await asyncio.gather(*(_collect(s) for s in streams))

    async def _collect(stream):
        return "".join([delta async for delta in stream])

    texts = asyncio.run(go())
    assert len(texts) == 3
    assert all(t.strip() for t in texts)


ESSAY = "Write a detailed multi-paragraph essay about the Roman empire."


def _bounded(coro, timeout=60):
    return asyncio.run(asyncio.wait_for(coro, timeout))


async def _consume(stream):
    deltas = []
    try:
        async for delta in stream:
            deltas.append(delta)
    except GenerationError as error:
        return deltas, error
    return deltas, None


def _all_blocks_free(runtime):
    return all(sorted(pool.allocator.free) == list(range(pool.num_blocks))
               for pool in runtime.engine.pools)


@pytest.mark.parametrize("max_tokens", [0, -5])
def test_submit_rejects_non_positive_max_tokens(max_tokens):
    runtime = _runtime()
    with pytest.raises(ValueError):
        runtime.submit("Hi", max_tokens=max_tokens)
    assert runtime.streams == []


def test_cancel_mid_stream_frees_the_request():
    async def go():
        runtime = _runtime()
        async with runtime.running():
            stream = runtime.submit(ESSAY, max_tokens=200)
            await stream.__anext__()
            stream.cancel()
            await asyncio.sleep(0.05)
        return runtime, stream.request

    runtime, req = _bounded(go())
    assert not req.done
    assert len(req.output_tokens) < 200
    assert runtime.streams == []
    assert not runtime.engine.running and not runtime.engine.waiting
    assert _all_blocks_free(runtime)


def test_step_failure_fails_running_stream_spares_waiting_and_loop_survives(fail_step):
    async def go():
        runtime = _runtime(max_batch=1)
        fail_step(runtime, on_call=3)
        async with runtime.running():
            running = runtime.submit(ESSAY, max_tokens=64)
            queued = runtime.submit("What is the capital of France?", max_tokens=16)
            results = await asyncio.gather(_consume(running), _consume(queued))
            later = await _consume(runtime.submit("Name a primary color.", max_tokens=8))
        return runtime, results, later, running, queued

    runtime, results, later, running, queued = _bounded(go())
    (running_deltas, running_error), (queued_deltas, queued_error) = results

    assert isinstance(running_error, GenerationError)
    assert "injected step failure" in str(running_error)
    assert running_deltas
    assert not running.request.done
    assert len(running.request.output_tokens) < 64
    assert queued_error is None and "".join(queued_deltas).strip()
    assert queued.stats is not None
    assert later[1] is None and "".join(later[0]).strip()
    assert runtime.streams == []
    assert _all_blocks_free(runtime)


def test_streaming_failure_is_isolated_to_its_stream():
    async def go():
        runtime = _runtime()
        async with runtime.running():
            poisoned = runtime.submit(ESSAY, max_tokens=32)
            healthy = runtime.submit("What is the capital of France?", max_tokens=16)

            def explode(token):
                raise ValueError("injected decode failure")

            poisoned._detok.add = explode
            results = await asyncio.gather(_consume(poisoned), _consume(healthy))
        return runtime, results, poisoned

    runtime, results, poisoned = _bounded(go())
    (_, poisoned_error), (healthy_deltas, healthy_error) = results

    assert isinstance(poisoned_error, GenerationError)
    assert "injected decode failure" in str(poisoned_error)
    assert not poisoned.request.done
    assert healthy_error is None and "".join(healthy_deltas).strip()
    assert runtime.streams == []
    assert _all_blocks_free(runtime)


def test_metrics_reports_engine_state():
    runtime = _runtime()
    runtime.submit("What is the capital of France?", max_tokens=4)
    metrics = runtime.metrics()
    assert metrics["waiting"] == 1
    assert metrics["running"] == 0
    assert metrics["preemptions"] == 0
    assert metrics["free_blocks"] == metrics["total_blocks"] == 64
    assert metrics["active_mb"] > 0
    assert metrics["scheduler"] == "fifo"
    assert metrics["max_batch"] == 32 and metrics["swap_min_tokens"] is None
    assert metrics["peak_rss_mb"] >= metrics["rss_mb"] > 0
    assert metrics["ask_fallbacks"] == metrics["frames_reprepared"] == 0


def test_stats_split_ttft_into_queue_and_prefill():
    req = Request([1])
    req.arrival_time, req.prepared_time, req.admitted_time = 10.0, 10.25, 10.5
    req.encoded_time, req.first_token_time, req.finish_time = 10.6, 10.75, 12.0
    stats = _stats(req)
    assert (stats["prepare_ms"], stats["queue_ms"], stats["encode_ms"], stats["prefill_ms"], stats["decode_ms"]) == (250.0, 250.0, 100.0, 150.0, 1250.0)
    assert stats["prepare_ms"] + stats["queue_ms"] + stats["encode_ms"] + stats["prefill_ms"] == stats["ttft_ms"]
    assert stats["media"] == 0


def test_enqueue_rejects_when_the_waiting_queue_is_full():
    runtime = MiniserveRuntime(llama, num_blocks=64, max_waiting=1)
    runtime.submit("Hi", max_tokens=4)
    with pytest.raises(ServerBusy):
        runtime.submit("Hi again", max_tokens=4)
    assert runtime.rejected == 1 and len(runtime.engine.waiting) == 1


def test_preparing_slot_limits_concurrent_prepares():
    runtime = MiniserveRuntime(llama, num_blocks=64, max_preparing=1)
    with runtime.preparing_slot():
        with pytest.raises(ServerBusy):
            runtime.check_capacity()
    runtime.check_capacity()
    assert runtime.preparing == 0


def test_expired_request_ends_its_stream_with_an_error():
    async def go():
        runtime = MiniserveRuntime(llama, num_blocks=64, max_wait=1.0)
        async with runtime.running():
            stream = runtime.enqueue(llama.prepare("Hi")[0], [], 4, time.time() - 5)
            return [delta async for delta in stream]

    with pytest.raises(GenerationError, match="timed out"):
        asyncio.run(go())


def test_closing_a_stream_cancels_its_pending_frame():
    runtime = MiniserveRuntime(FakeAdapter(), num_blocks=64)
    stream = runtime.open_stream(fps=10)
    item = Media(positions=[0, 1], data=np.zeros((1, 1)), key="frame")
    assert stream.admit(0.0) is None
    asyncio.run(runtime.ingest(stream, "frame", [item]))
    assert list(runtime.engine.prefetch) == [item]
    runtime.close_stream(stream.id)
    assert not runtime.engine.prefetch


def test_engine_steps_on_its_own_thread():
    async def go():
        runtime = _runtime()
        threads, real_step = set(), runtime.engine.step

        def step():
            threads.add(threading.current_thread().name)
            return real_step()

        runtime.engine.step = step
        async with runtime.running():
            text = "".join([delta async for delta in runtime.submit("Hi", max_tokens=4)])
        return runtime, threads, text

    runtime, threads, text = _bounded(go())
    assert threads == {"engine"} and text.strip()
    assert not runtime.engine.waiting and not runtime.engine.running

