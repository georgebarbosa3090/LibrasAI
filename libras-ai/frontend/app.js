/*
 * LibrasAI — frontend
 *
 * O MediaPipe roda no navegador; só os pontos das mãos vão para o servidor.
 * Cada frame é convertido no MESMO formato bruto usado no treino
 * (src/features.py): 126 valores = [mão esquerda 63 | mão direita 63],
 * em coordenadas de imagem ESPELHADA (visão selfie), como o coletor Python.
 *
 * Backend remoto (ex.: Colab + ngrok): abra a página com
 *   ?ws=wss://seu-endereco.ngrok-free.app/ws/predict
 */

const NUM_LANDMARKS = 21;
const HAND_SIZE = NUM_LANDMARKS * 3;          // 63
const RAW_FRAME_SIZE = HAND_SIZE * 2;         // 126
const SLOT = { Left: 0, Right: 1 };

let sequenceLength = 30;      // atualizado pela mensagem "status" do servidor
const STRIDE = 5;             // envia uma janela a cada 5 frames novos
const MAX_GAP_FRAMES = 15;    // sem mãos por ~0,5 s => fim do sinal, zera o buffer

const $ = (id) => document.getElementById(id);
const videoElement = $('input_video');
const canvasElement = $('output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const signPanel = $('sign-panel');
const chatContainer = $('chat-container');
const bufferBar = $('buffer-bar');
const wsStatus = $('ws-status');
const metricTotal = $('metric-total');
const metricHands = $('metric-hands');
const statusOverlay = $('status-overlay');
const modelBanner = $('model-banner');
const btnWebcam = $('btn-webcam');
const btnVideo = $('btn-video');
const videoUpload = $('video-upload');
const currentContextText = $('current-context-text');
const btnClearContext = $('btn-clear-context');
const aiChatInput = $('ai-chat-input');
const btnSendMessage = $('btn-send-message');

let ws = null;
let frames = [];
let framesSinceSend = 0;
let gapFrames = 0;
let awaitingResponse = false;
let totalPredictions = 0;
let currentContext = [];
let activeSource = 'webcam';

// ─── Conversão para o formato canônico ──────────────────────────────────────
// O vídeo chega ao MediaPipe SEM espelhar. Para ficar igual ao coletor Python
// (que espelha antes de detectar): x -> 1 - x e troca Left <-> Right.
function toRawFrame(results) {
    const frame = new Array(RAW_FRAME_SIZE).fill(0);
    const hands = results.multiHandLandmarks || [];
    const handedness = results.multiHandedness || [];
    const used = [false, false];

    hands.forEach((landmarks, i) => {
        const reported = handedness[i] && handedness[i].label;
        const label = reported === 'Left' ? 'Right' : reported === 'Right' ? 'Left' : null;
        let slot = label in SLOT ? SLOT[label] : -1;
        if (slot < 0 || used[slot]) slot = used.indexOf(false);
        if (slot < 0) return;
        used[slot] = true;

        landmarks.forEach((lm, j) => {
            const base = slot * HAND_SIZE + j * 3;
            frame[base] = 1 - lm.x;
            frame[base + 1] = lm.y;
            frame[base + 2] = lm.z;
        });
    });
    return frame;
}

function updateBufferBar() {
    const pct = Math.min(frames.length / sequenceLength, 1) * 100;
    bufferBar.style.width = pct + '%';
}

function resetBuffer(notifyServer) {
    frames = [];
    framesSinceSend = 0;
    updateBufferBar();
    if (notifyServer) send({ type: 'reset' });
}

function pushFrame(results) {
    const hasHands = results.multiHandLandmarks && results.multiHandLandmarks.length > 0;

    if (hasHands) {
        gapFrames = 0;
    } else {
        gapFrames++;
        if (frames.length === 0) return;               // nada a acompanhar
        if (gapFrames >= MAX_GAP_FRAMES) {              // sinal terminou
            resetBuffer(true);
            return;
        }
    }

    // Frames sem mão no meio do sinal entram como zeros (mantém o tempo real)
    frames.push(toRawFrame(results));
    if (frames.length > sequenceLength) frames.shift();
    framesSinceSend++;
    updateBufferBar();

    if (frames.length === sequenceLength && framesSinceSend >= STRIDE && !awaitingResponse) {
        if (send({ type: 'sequence', frames })) {
            awaitingResponse = true;
            framesSinceSend = 0;
        }
    }
}

// ─── WebSocket ──────────────────────────────────────────────────────────────
function websocketUrl() {
    const override = new URLSearchParams(window.location.search).get('ws');
    if (override) return override;
    if (window.location.protocol === 'file:') return 'ws://localhost:8000/ws/predict';
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${window.location.host}/ws/predict`;
}

function send(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(payload));
        return true;
    }
    return false;
}

function connectWebSocket() {
    ws = new WebSocket(websocketUrl());

    ws.onopen = () => {
        wsStatus.textContent = 'Conectado';
        wsStatus.className = 'metric-value accent-green';
    };

    ws.onclose = () => {
        wsStatus.textContent = 'Desconectado';
        wsStatus.className = 'metric-value';
        awaitingResponse = false;
        setTimeout(connectWebSocket, 3000);
    };

    ws.onmessage = (event) => {
        let data;
        try { data = JSON.parse(event.data); } catch { return; }

        switch (data.type) {
            case 'status': handleStatus(data); break;
            case 'prediction': awaitingResponse = false; handlePrediction(data); break;
            case 'chat': addChatMessage('LibrasAI', data.text, 'assistant'); break;
            case 'error': awaitingResponse = false; console.warn('[LibrasAI]', data.message); break;
        }
    };
}

function handleStatus(data) {
    if (data.sequence_length) sequenceLength = data.sequence_length;
    if (data.model_loaded) {
        modelBanner.hidden = true;
    } else {
        modelBanner.hidden = false;
        modelBanner.textContent =
            'Modelo ainda não treinado. Colete amostras (python -m src.capture.collector) ' +
            'e treine (python -m src.model.trainer). A câmera funciona, mas não há reconhecimento.';
    }
}

function formatSign(label) {
    return label.replace(/_/g, ' ');
}

function handlePrediction(data) {
    totalPredictions++;
    metricTotal.textContent = totalPredictions;

    signPanel.replaceChildren();
    const name = document.createElement('div');
    const conf = document.createElement('div');
    name.className = 'sign-name';
    conf.className = 'sign-confidence';

    if (data.label) {
        name.textContent = formatSign(data.label);
        conf.textContent = `Confiança: ${(data.confidence * 100).toFixed(1)}%`;
    } else {
        name.textContent = '…';
        const best = data.top && data.top[0];
        conf.textContent = best
            ? `Incerto (talvez ${formatSign(best[0])}, ${(best[1] * 100).toFixed(0)}%)`
            : 'Incerto';
    }
    signPanel.append(name, conf);

    if (data.committed && data.label) {
        const sign = formatSign(data.label);
        currentContext.push(sign);
        currentContextText.textContent = currentContext.join(' ');
        addChatMessage(sign, data.response || '', 'sign');
    }
}

function addChatMessage(title, text, kind) {
    const msg = document.createElement('div');
    msg.className = `chat-message chat-${kind}`;
    const head = document.createElement('div');
    head.className = 'chat-sinal';
    head.textContent = title;
    const body = document.createElement('div');
    body.className = 'chat-text';
    body.textContent = text;
    msg.append(head, body);
    chatContainer.append(msg);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

// ─── MediaPipe ──────────────────────────────────────────────────────────────
const MP_HANDS_VERSION = '0.4.1675469240';
const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands@${MP_HANDS_VERSION}/${file}`,
});
hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1,
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.5,
});
hands.onResults(onResults);

function onResults(results) {
    statusOverlay.hidden = true;

    canvasElement.width = videoElement.videoWidth;
    canvasElement.height = videoElement.videoHeight;
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    const detected = results.multiHandLandmarks || [];
    metricHands.textContent = detected.length ? `${detected.length}` : 'Nenhuma';
    metricHands.className = detected.length ? 'metric-value accent-cyan' : 'metric-value accent-purple';

    for (const landmarks of detected) {
        drawConnectors(canvasCtx, landmarks, HAND_CONNECTIONS, { color: '#22d3ee', lineWidth: 4 });
        drawLandmarks(canvasCtx, landmarks, { color: '#a78bfa', lineWidth: 1, radius: 3 });
    }
    canvasCtx.restore();

    pushFrame(results);
}

// ─── Fontes de vídeo ────────────────────────────────────────────────────────
async function processVideoFrame() {
    if (activeSource !== 'video' || videoElement.paused || videoElement.ended) return;
    await hands.send({ image: videoElement });
    requestAnimationFrame(processVideoFrame);
}

videoElement.addEventListener('play', () => {
    if (activeSource === 'video') processVideoFrame();
});

function setMirrored(mirrored) {
    const t = mirrored ? 'scaleX(-1)' : 'none';
    videoElement.style.transform = t;
    canvasElement.style.transform = t;
}

btnWebcam.addEventListener('click', () => {
    if (activeSource === 'webcam') return;
    activeSource = 'webcam';
    btnWebcam.classList.add('active');
    btnVideo.classList.remove('active');
    videoElement.removeAttribute('src');
    videoElement.controls = false;
    setMirrored(true);
    resetBuffer(true);
    startCamera();
});

btnVideo.addEventListener('click', () => {
    activeSource = 'video';
    btnVideo.classList.add('active');
    btnWebcam.classList.remove('active');
    camera.stop();
    setMirrored(false);
    resetBuffer(true);
    videoUpload.click();
});

videoUpload.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    videoElement.src = URL.createObjectURL(file);
    videoElement.controls = true;
    videoElement.play();
});

// ─── Contexto e chat ────────────────────────────────────────────────────────
btnClearContext.addEventListener('click', () => {
    currentContext = [];
    currentContextText.textContent = 'Nenhum sinal detectado ainda...';
    resetBuffer(true);
});

btnSendMessage.addEventListener('click', () => {
    const text = aiChatInput.value.trim();
    if (!text) return;
    addChatMessage('Você', text, 'user');
    send({ type: 'chat', text, context: currentContext.join(' ') });
    aiChatInput.value = '';
});

aiChatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') btnSendMessage.click();
});

// ─── Inicialização ──────────────────────────────────────────────────────────
const camera = new Camera(videoElement, {
    onFrame: async () => {
        if (activeSource === 'webcam') await hands.send({ image: videoElement });
    },
    width: 640,
    height: 480,
});

function startCamera() {
    statusOverlay.hidden = false;
    statusOverlay.textContent = 'Carregando câmera e MediaPipe...';
    camera.start().catch((err) => {
        statusOverlay.textContent =
            'Não foi possível acessar a câmera. Verifique a permissão do navegador ou use "Vídeo gravado".';
        console.error(err);
    });
}

setMirrored(true);
startCamera();
connectWebSocket();
