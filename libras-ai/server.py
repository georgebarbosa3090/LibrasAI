"""
server.py
Backend FastAPI: serve o frontend e faz a inferência via WebSocket.

Uso:
    uvicorn server:app --reload            (a partir da pasta libras-ai/)
    python server.py

Protocolo do WebSocket (/ws/predict), mensagens JSON:

  Cliente -> servidor
    {"type": "sequence", "frames": [[274 floats] x 30]}   janela de frames brutos
    {"type": "reset"}                                      mãos saíram do quadro
    {"type": "chat", "text": "...", "context": "..."}      chat livre

  Servidor -> cliente
    {"type": "status", "model_loaded": bool, "classes": [...], "sequence_length": 30,
     "feature_set": str|null, "layout": {...}}   layout = src.features.raw_layout()
    {"type": "prediction", "label": str|null, "confidence": float,
     "top": [[label, conf], ...], "committed": bool, "response": str|null}
    {"type": "chat", "text": "..."}
    {"type": "error", "message": "..."}
"""

import json
import logging
from collections import Counter, deque
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from src.dialog.intent_mapper import IntentMapper
from src.features import SEQUENCE_LENGTH, raw_layout
from src.model.artifacts import MODELS_DIR, model_available

log = logging.getLogger("librasai")

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

SMOOTHING_WINDOW = 5     # últimas N predições consideradas
MIN_AGREEMENT = 3        # votos necessários para confirmar um sinal
MAX_CHAT_CHARS = 1000


class SignSession:
    """
    Estado de UMA conexão: suavização temporal e último sinal confirmado.
    Um sinal só é "confirmado" (e vai para o chat) quando aparece em
    MIN_AGREEMENT das últimas SMOOTHING_WINDOW janelas e difere do anterior.
    """

    def __init__(self):
        self.window = deque(maxlen=SMOOTHING_WINDOW)
        self.last_committed: Optional[str] = None
        self.mapper = IntentMapper()

    def update(self, label: Optional[str]) -> bool:
        self.window.append(label)
        votes = Counter(l for l in self.window if l is not None)
        if not votes:
            return False
        best, count = votes.most_common(1)[0]
        if best == label and count >= MIN_AGREEMENT and best != self.last_committed:
            self.last_committed = best
            return True
        return False

    def reset(self):
        self.window.clear()
        self.last_committed = None


def _load_default_predictor():
    if not model_available(MODELS_DIR):
        log.warning("Modelo não encontrado em %s. Rode: python -m src.model.trainer", MODELS_DIR)
        return None
    try:
        from src.model.predictor import Predictor
        predictor = Predictor(MODELS_DIR)
        log.info("Modelo carregado: %d classes", len(predictor.class_names))
        return predictor
    except Exception:
        log.exception("Falha ao carregar o modelo; servidor seguirá sem predição.")
        return None


def create_app(predictor=None, load_model: bool = True) -> FastAPI:
    """
    Cria a aplicação. ``predictor`` permite injetar um modelo (testes).
    """
    if predictor is None and load_model:
        predictor = _load_default_predictor()

    app = FastAPI(title="LibrasAI API")
    app.state.predictor = predictor
    app.state.metrics = {"total_predictions": 0, "active_connections": 0}

    @app.get("/api/health")
    def health():
        p = app.state.predictor
        return {
            "status": "ok",
            "model_loaded": p is not None,
            "classes": p.class_names if p else [],
            "feature_set": p.feature_set if p else None,
            "feature_version": p.metadata.get("feature_version") if p else None,
            "raw_format": raw_layout()["raw_format"],
        }

    @app.get("/api/metrics")
    def metrics():
        return app.state.metrics

    @app.websocket("/ws/predict")
    async def ws_predict(ws: WebSocket):
        await ws.accept()
        session = SignSession()
        p = app.state.predictor
        app.state.metrics["active_connections"] += 1

        await ws.send_json({
            "type": "status",
            "model_loaded": p is not None,
            "classes": p.class_names if p else [],
            "sequence_length": p.sequence_length if p else SEQUENCE_LENGTH,
            "feature_set": p.feature_set if p else None,
            "layout": raw_layout(),
        })

        try:
            while True:
                text = await ws.receive_text()
                try:
                    msg = json.loads(text)
                    if not isinstance(msg, dict):
                        raise ValueError
                except ValueError:
                    await ws.send_json({"type": "error", "message": "Mensagem JSON inválida."})
                    continue

                kind = msg.get("type")
                if kind == "sequence":
                    await _handle_sequence(ws, app, session, msg)
                elif kind == "reset":
                    session.reset()
                elif kind == "chat":
                    await _handle_chat(ws, msg)
                else:
                    await ws.send_json({"type": "error", "message": f"Tipo desconhecido: {kind!r}"})
        except WebSocketDisconnect:
            pass
        finally:
            app.state.metrics["active_connections"] -= 1

    # Frontend estático na raiz (index.html, app.js, styles.css).
    # Montado por último para não sobrepor /api e /ws.
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


async def _handle_sequence(ws: WebSocket, app: FastAPI, session: SignSession, msg: dict):
    predictor = app.state.predictor
    if predictor is None:
        await ws.send_json({
            "type": "error",
            "message": "Modelo não treinado. Rode: python -m src.model.trainer",
        })
        return

    try:
        probs = await run_in_threadpool(predictor.predict_proba, msg.get("frames"))
    except (ValueError, TypeError) as exc:
        await ws.send_json({"type": "error", "message": f"Sequência inválida: {exc}"})
        return

    app.state.metrics["total_predictions"] += 1
    result = predictor.classify(probs)
    label, confidence = result if result else (None, float(probs.max()))
    committed = session.update(label)

    response = None
    if committed:
        response = session.mapper.get_response(label).get("resposta")

    await ws.send_json({
        "type": "prediction",
        "label": label,
        "confidence": confidence,
        "top": predictor.top_k(probs, 3),
        "committed": committed,
        "response": response,
    })


async def _handle_chat(ws: WebSocket, msg: dict):
    text = str(msg.get("text", "")).strip()[:MAX_CHAT_CHARS]
    if not text:
        return
    # O agente de IA (LLM) entra na Fase 3. Por enquanto, resposta informativa.
    context = str(msg.get("context", "")).strip()[:MAX_CHAT_CHARS]
    reply = "O chat com IA ainda não está disponível nesta versão."
    if context:
        reply += f" Sinais reconhecidos até agora: {context}."
    await ws.send_json({"type": "chat", "text": reply})


app = create_app()


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
