import json

import pytest
from fastapi.testclient import TestClient

from server import MIN_AGREEMENT, SignSession, create_app
from src.features import raw_layout
from src.model.predictor import Predictor
from tests.helpers import CLASS_NAMES, FakeModel, make_metadata, make_raw_sequence, probs_for


def make_client(index=2, confidence=0.9, with_model=True):
    predictor = None
    if with_model:
        predictor = Predictor.from_model(FakeModel(probs_for(index, confidence)), make_metadata())
    return TestClient(create_app(predictor=predictor, load_model=False)), predictor


def sequence_msg():
    return {"type": "sequence", "frames": make_raw_sequence().tolist()}


class TestHttp:
    def test_index_and_assets_served_from_root(self):
        client, _ = make_client()
        r = client.get("/")
        assert r.status_code == 200 and "LibrasAI" in r.text
        assert client.get("/styles.css").status_code == 200
        assert client.get("/app.js").status_code == 200
        assert client.get("/landmarks.js").status_code == 200

    def test_health_with_model(self):
        client, _ = make_client()
        body = client.get("/api/health").json()
        assert body["model_loaded"] is True
        assert body["classes"] == CLASS_NAMES

    def test_health_without_model(self):
        client, _ = make_client(with_model=False)
        assert client.get("/api/health").json()["model_loaded"] is False


class TestWebSocket:
    def test_status_on_connect(self):
        client, _ = make_client()
        with client.websocket_connect("/ws/predict") as ws:
            status = ws.receive_json()
            assert status["type"] == "status"
            assert status["model_loaded"] is True
            assert status["sequence_length"] == 30
            assert status["feature_set"] == "holistic"
            assert status["layout"] == raw_layout()

    def test_prediction_and_commit_after_agreement(self):
        client, _ = make_client(index=2, confidence=0.9)
        with client.websocket_connect("/ws/predict") as ws:
            ws.receive_json()
            replies = []
            for _ in range(MIN_AGREEMENT + 1):
                ws.send_json(sequence_msg())
                replies.append(ws.receive_json())
        assert all(r["type"] == "prediction" and r["label"] == CLASS_NAMES[2] for r in replies)
        committed = [r["committed"] for r in replies]
        # confirma uma única vez, na MIN_AGREEMENT-ésima janela
        assert committed == [False] * (MIN_AGREEMENT - 1) + [True, False]
        assert replies[MIN_AGREEMENT - 1]["response"]

    def test_low_confidence_is_uncertain(self):
        client, _ = make_client(confidence=0.4)
        with client.websocket_connect("/ws/predict") as ws:
            ws.receive_json()
            ws.send_json(sequence_msg())
            r = ws.receive_json()
        assert r["label"] is None and r["committed"] is False
        assert r["top"][0][0] == CLASS_NAMES[2]

    def test_bad_messages_do_not_close_connection(self):
        client, _ = make_client()
        with client.websocket_connect("/ws/predict") as ws:
            ws.receive_json()
            ws.send_text("isso não é json")
            assert ws.receive_json()["type"] == "error"
            ws.send_json({"type": "sequence", "frames": [[0.0] * 42] * 30})
            assert ws.receive_json()["type"] == "error"
            ws.send_json({"type": "desconhecido"})
            assert ws.receive_json()["type"] == "error"
            ws.send_json({"type": "chat", "text": "olá", "context": "OI"})
            chat = ws.receive_json()
            assert chat["type"] == "chat" and "OI" in chat["text"]
            ws.send_json(sequence_msg())
            assert ws.receive_json()["type"] == "prediction"

    def test_without_model_reports_error(self):
        client, _ = make_client(with_model=False)
        with client.websocket_connect("/ws/predict") as ws:
            assert ws.receive_json()["model_loaded"] is False
            ws.send_json(sequence_msg())
            r = ws.receive_json()
        assert r["type"] == "error" and "trainer" in r["message"]

    def test_sessions_are_isolated(self):
        client, _ = make_client()
        with client.websocket_connect("/ws/predict") as a, client.websocket_connect("/ws/predict") as b:
            a.receive_json(); b.receive_json()
            for _ in range(MIN_AGREEMENT - 1):
                a.send_json(sequence_msg()); a.receive_json()
            b.send_json(sequence_msg())
            assert b.receive_json()["committed"] is False


class TestSignSession:
    def test_reset_allows_same_sign_again(self):
        s = SignSession()
        assert [s.update("OI") for _ in range(MIN_AGREEMENT)][-1] is True
        assert s.update("OI") is False
        s.reset()
        assert [s.update("OI") for _ in range(MIN_AGREEMENT)][-1] is True

    def test_none_does_not_commit(self):
        s = SignSession()
        assert not any(s.update(None) for _ in range(10))
