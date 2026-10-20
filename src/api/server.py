import asyncio
import base64
import io
import json
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

from src.api.runtime import GenerationError, MiniserveRuntime, ServerBusy
from src.engine.scheduler import FifoScheduler, PriorityScheduler
from src.models.registry import load_adapter

runtime = None


def load_scheduler():
    weight = os.environ.get("MINISERVE_AGE_WEIGHT")
    return PriorityScheduler(float(weight)) if weight is not None else FifoScheduler()


SETTINGS = (
    ("MINISERVE_MAX_BATCH", "max_batch", int),
    ("MINISERVE_KV_BLOCKS", "num_blocks", int),
    ("MINISERVE_SWAP_MIN_TOKENS", "swap_min_tokens", int),
    ("MINISERVE_ENCODE_CACHE_MB", "encode_cache_mb", int),
    ("MINISERVE_MAX_WAITING", "max_waiting", int),
    ("MINISERVE_MAX_PREPARING", "max_preparing", int),
    ("MINISERVE_MAX_QUEUE_WAIT", "max_wait", float),
)


def engine_settings():
    settings = {"scheduler": load_scheduler()}
    for name, key, kind in SETTINGS:
        if name in os.environ:
            settings[key] = kind(os.environ[name])
    return settings


@asynccontextmanager
async def lifespan(app):
    global runtime
    if runtime is None:
        runtime = MiniserveRuntime(load_adapter(), **engine_settings())
    async with runtime.running():
        yield


app = FastAPI(lifespan=lifespan)


class MediaItem(BaseModel):
    type: str
    data: str


class Prompt(BaseModel):
    prompt: str
    max_tokens: int = Field(128, gt=0)
    media: list[MediaItem] = []


class StreamOptions(BaseModel):
    fps: float = Field(1.0, gt=0)
    window: int = Field(30, gt=0)


class Frame(BaseModel):
    data: str


class Question(BaseModel):
    prompt: str
    max_tokens: int = Field(128, gt=0)


def _decode_image(raw):
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError as e:
        raise ValueError(f"invalid image: {e}") from e


DECODERS = {"image": _decode_image, "frame": _decode_image}


def _decode(kind, raw):
    decode = DECODERS.get(kind)
    return {"type": kind, "data": decode(raw) if decode else raw}


def decode_media(item):
    return _decode(item.type, base64.b64decode(item.data))


def _sse(payload):
    return f"data: {json.dumps(payload)}\n\n"


async def events(stream, is_disconnected):
    try:
        async for delta in stream:
            if await is_disconnected():
                return
            yield _sse({"delta": delta})
        yield _sse({"done": True, **stream.stats})
    except GenerationError as e:
        yield _sse({"error": str(e)})
    finally:
        stream.cancel()


def _busy(e):
    return HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "1"})


async def _body(request, model):
    try:
        return model.model_validate(await request.json())
    except ValidationError as e:
        raise RequestValidationError(e.errors()) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"invalid JSON: {e}") from e


async def _respond(prompt, max_tokens, load_media, request):
    arrival = time.time()
    try:
        with runtime.preparing_slot():
            ids, items = await asyncio.to_thread(lambda: runtime.adapter.prepare(prompt, load_media()))
        stream = runtime.enqueue(ids, items, max_tokens, arrival)
    except ServerBusy as e:
        raise _busy(e)
    except (ValueError, NotImplementedError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return StreamingResponse(events(stream, request.is_disconnected), media_type="text/event-stream")


def _media_stream(stream_id):
    stream = runtime.media_streams.get(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail=f"unknown stream {stream_id}")
    return stream


def _prepare_frame(raw):
    frame = _decode("frame", raw)
    return frame["data"], runtime.adapter.prepare("", [frame])[1]


def _fill_missing(missing, frames):
    for item in missing:
        item.data = runtime.adapter.prepare("", [{"type": "frame", "data": frames[item.key]}])[1][0].data


async def _take_frame(stream, read):
    reason = stream.admit(time.time())
    if reason:
        return {"kept": False, "reason": reason}
    try:
        with runtime.preparing_slot():
            frame, items = await asyncio.to_thread(_prepare_frame, await read())
    except ServerBusy:
        stream.reject(time.time())
        raise
    await runtime.ingest(stream, frame, items)
    return {"kept": True}


@app.post("/generate")
async def generate(request: Request):
    try:
        runtime.check_capacity()
    except ServerBusy as e:
        raise _busy(e)
    body = await _body(request, Prompt)
    return await _respond(body.prompt, body.max_tokens, lambda: [decode_media(m) for m in body.media], request)


@app.post("/streams")
async def open_stream(body: StreamOptions):
    return {"stream_id": runtime.open_stream(body.fps, body.window).id}


@app.post("/streams/{stream_id}/frames")
async def add_frame(stream_id: str, request: Request):
    stream = _media_stream(stream_id)

    async def read():
        return base64.b64decode((await _body(request, Frame)).data)

    try:
        return await _take_frame(stream, read)
    except ServerBusy as e:
        raise _busy(e)
    except (ValueError, NotImplementedError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.websocket("/streams/{stream_id}/ws")
async def stream_frames(socket: WebSocket, stream_id: str):
    stream = runtime.media_streams.get(stream_id)
    if stream is None:
        await socket.close(code=4404)
        return
    await socket.accept()
    latest, arrived = [], asyncio.Event()

    async def receive():
        while (message := await socket.receive())["type"] != "websocket.disconnect":
            if message.get("bytes") is not None:
                stream.skipped += len(latest)
                latest[:] = [message["bytes"]]
                arrived.set()

    receiver = asyncio.create_task(receive())
    try:
        while runtime.media_streams.get(stream_id) is stream:
            waiter = asyncio.create_task(arrived.wait())
            await asyncio.wait({receiver, waiter}, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            if receiver.done():
                break
            arrived.clear()
            data = latest.pop()

            async def read():
                return data

            try:
                reply = await _take_frame(stream, read)
            except ServerBusy as e:
                reply = {"kept": False, "reason": str(e)}
            except (ValueError, NotImplementedError) as e:
                reply = {"error": str(e)}
            await socket.send_json(reply)
    except WebSocketDisconnect:
        pass
    finally:
        receiver.cancel()
        await asyncio.gather(receiver, return_exceptions=True)


@app.post("/streams/{stream_id}/ask")
async def ask(stream_id: str, request: Request):
    stream = _media_stream(stream_id)
    if not stream.frames:
        raise HTTPException(status_code=400, detail="stream has no frames yet")
    try:
        runtime.check_capacity()
    except ServerBusy as e:
        raise _busy(e)
    body = await _body(request, Question)
    keys, frames, arrival = stream.keys(), {key: frame for frame, key in stream.frames}, time.time()
    try:
        with runtime.preparing_slot():
            ids, items = await asyncio.to_thread(runtime.adapter.layout, body.prompt, keys)
            missing = runtime.attach_cached(items)
            if missing:
                runtime.ask_fallbacks += 1
                runtime.frames_reprepared += len(missing)
                await asyncio.to_thread(_fill_missing, missing, frames)
        response = runtime.enqueue(ids, items, body.max_tokens, arrival)
    except ServerBusy as e:
        raise _busy(e)
    except NotImplementedError:
        return await _respond(body.prompt, body.max_tokens, lambda: [{"type": "frame", "data": f} for f, _ in stream.frames], request)
    return StreamingResponse(events(response, request.is_disconnected), media_type="text/event-stream")


@app.delete("/streams/{stream_id}")
async def close_stream(stream_id: str):
    stream = runtime.close_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail=f"unknown stream {stream_id}")
    return {"kept": stream.kept, "skipped": stream.skipped, "dropped": stream.dropped}


@app.get("/metrics")
async def metrics():
    return runtime.metrics()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
