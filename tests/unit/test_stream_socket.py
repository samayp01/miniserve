import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from fastapi.websockets import WebSocketDisconnect
from PIL import Image

import src.api.server as server
from src.api.runtime import MiniserveRuntime
from src.engine.request import Media
from tests.unit.fakes import FakeAdapter


class FrameAdapter(FakeAdapter):
    def prepare(self, prompt, media=()):
        keys = [str(item["data"].getpixel((0, 0))) for item in media]
        return [1, 2], [Media(positions=[0, 1], data=np.zeros((1, 1)), key=key) for key in keys]


def _png(shade):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (shade, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def served(monkeypatch):
    runtime = MiniserveRuntime(FrameAdapter(), num_blocks=64)
    monkeypatch.setattr(server, "runtime", runtime)
    with TestClient(server.app) as client:
        yield client, runtime


def test_unknown_stream_closes_the_socket(served):
    client, _ = served
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/streams/nope/ws") as socket:
            socket.receive_json()
    assert closed.value.code == 4404


def test_frame_over_the_socket_is_kept(served):
    client, runtime = served
    stream_id = client.post("/streams", json={"fps": 100}).json()["stream_id"]
    with client.websocket_connect(f"/streams/{stream_id}/ws") as socket:
        socket.send_bytes(_png(1))
        assert socket.receive_json() == {"kept": True}
    assert runtime.media_streams[stream_id].kept == 1


def test_bad_frame_gets_an_error_and_the_socket_stays_open(served):
    client, _ = served
    stream_id = client.post("/streams", json={"fps": 100}).json()["stream_id"]
    with client.websocket_connect(f"/streams/{stream_id}/ws") as socket:
        socket.send_bytes(b"not an image")
        assert "invalid image" in socket.receive_json()["error"]
        socket.send_bytes(_png(1))
        assert "kept" in socket.receive_json()


def test_only_the_latest_frame_waits_while_one_is_prepared(served, monkeypatch):
    client, runtime = served
    real = server._prepare_frame

    def slow(raw):
        time.sleep(0.3)
        return real(raw)

    monkeypatch.setattr(server, "_prepare_frame", slow)
    stream_id = client.post("/streams", json={"fps": 100}).json()["stream_id"]
    with client.websocket_connect(f"/streams/{stream_id}/ws") as socket:
        for shade in (1, 2, 3):
            socket.send_bytes(_png(shade))
        replies = [socket.receive_json(), socket.receive_json()]
    stream = runtime.media_streams[stream_id]
    assert replies[0] == {"kept": True} and stream.skipped == 1
    assert [key for _, key in stream.frames][0] == "(1, 0, 0)"
