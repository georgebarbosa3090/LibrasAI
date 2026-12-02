/*
 * LibrasAI — frontend
 *
 * O MediaPipe Holistic roda no navegador; só os pontos (mãos, pose e rosto)
 * vão para o servidor. Cada frame é convertido no MESMO formato bruto usado
 * no treino (src/features.py) por landmarks.js, com o layout enviado pelo
 * servidor. A imagem é espelhada ANTES da detecção, como no coletor Python
 * e no importador de vídeos.
 *
 * Backend remoto (ex.: Colab + ngrok): abra a página com
 *   ?ws=wss://seu-endereco.ngrok-free.app/ws/predict
 */

const EXPECTED_RAW_FORMAT = 'holistic-raw-v1';

let sequenceLength = 30;      // atualizado pela mensagem "status" do servidor
let layout = null;            // formato bruto, enviado pelo servidor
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

// Canvas fora da tela onde o vídeo é desenhado espelhado antes do MediaPipe
const mirrorCanvas = document.createElement('canvas');
const mirrorCtx = mirrorCanvas.getContext('2d');

let ws = null;
let frames = [];
let framesSinceSend = 0;
let gapFrames = 0;
let awaitingResponse = false;
let totalPredictions = 0;
let currentContext = [];
let activeSource = 'webcam';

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
    if (!layout) return;                               // aguardando o servidor
    const hasHands = LibrasLandmarks.hasHands(results);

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
    const aspect = mirrorCanvas.width / (mirrorCanvas.height || 1);
    frames.push(LibrasLandmarks.buildRawFrame(results, layout, aspect));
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
    if (!data.layout || data.layout.raw_format !== EXPECTED_RAW_FORMAT) {
        layout = null;
        showBanner('Servidor e página em versões diferentes. Atualize o servidor e recarregue a página.');
        return;
    }
    layout = data.layout;
    resetBuffer(false);
    if (data.model_loaded) {
        modelBanner.hidden = true;
    } else {
        showBanner(
            'Modelo ainda não treinado. Importe uma base (python -m src.datasets.importer) ou ' +
            'colete amostras (python -m src.capture.collector) e treine (python -m src.model.trainer). ' +
            'A câmera funciona, mas não há reconhecimento.');
    }
}

function showBanner(text) {
    modelBanner.hidden = false;
    modelBanner.textContent = text;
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

// ─── MediaPipe Holistic ─────────────────────────────────────────────────────
const MP_HOLISTIC_VERSION = '0.5.1675471629';
const holistic = new Holistic({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic@${MP_HOLISTIC_VERSION}/${file}`,
});
holistic.setOptions({
    modelComplexity: 1,
    smoothLandmarks: true,
    enableSegmentation: false,
    refineFaceLandmarks: false,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
});
holistic.onResults(onResults);

// Espelha o frame atual e envia ao MediaPipe
async function sendFrame() {
    const w = videoElement.videoWidth;
    const h = videoElement.videoHeight;
    if (!w || !h) return;
    if (mirrorCanvas.width !== w || mirrorCanvas.height !== h) {
        mirrorCanvas.width = w;
        mirrorCanvas.height = h;
    }
    mirrorCtx.setTransform(-1, 0, 0, 1, w, 0);
    mirrorCtx.drawImage(videoElement, 0, 0, w, h);
    await holistic.send({ image: mirrorCanvas });
}

function describeDetection(results) {
    const nHands = (results.leftHandLandmarks ? 1 : 0) + (results.rightHandLandmarks ? 1 : 0);
    const parts = [nHands === 1 ? '1 mão' : `${nHands} mãos`];
    if (results.faceLandmarks) parts.push('rosto');
    if (results.poseLandmarks) parts.push('corpo');
    return { text: parts.join(' · '), any: nHands > 0 };
}

function onResults(results) {
    statusOverlay.hidden = true;

    canvasElement.width = mirrorCanvas.width;
    canvasElement.height = mirrorCanvas.height;
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    const detection = describeDetection(results);
    metricHands.textContent = detection.text;
    metricHands.className = detection.any ? 'metric-value accent-cyan' : 'metric-value accent-purple';

    if (results.poseLandmarks && typeof POSE_CONNECTIONS !== 'undefined') {
        drawConnectors(canvasCtx, results.poseLandmarks, POSE_CONNECTIONS,
            { color: 'rgba(241,245,249,0.45)', lineWidth: 2 });
    }
    if (results.faceLandmarks && layout) {
        const facePoints = layout.face_indices.map((i) => results.faceLandmarks[i]).filter(Boolean);
        drawLandmarks(canvasCtx, facePoints, { color: '#fcd34d', fillColor: '#fcd34d', lineWidth: 0, radius: 1.5 });
    }
    for (const hand of [results.leftHandLandmarks, results.rightHandLandmarks]) {
        if (!hand) continue;
        drawConnectors(canvasCtx, hand, HAND_CONNECTIONS, { color: '#22d3ee', lineWidth: 4 });
        drawLandmarks(canvasCtx, hand, { color: '#a78bfa', lineWidth: 1, radius: 3 });
    }
    canvasCtx.restore();

    pushFrame(results);
}

// ─── Fontes de vídeo ────────────────────────────────────────────────────────
async function processVideoFrame() {
    if (activeSource !== 'video' || videoElement.paused || videoElement.ended) return;
    await sendFrame();
    requestAnimationFrame(processVideoFrame);
}

videoElement.addEventListener('play', () => {
    if (activeSource === 'video') processVideoFrame();
});

// Os pontos estão em coordenadas da imagem espelhada. Webcam: mostra o vídeo
// espelhado (efeito espelho) e o desenho como está. Vídeo gravado: mostra o
// vídeo original e espelha o desenho de volta para alinhar.
function setMirrored(mirrored) {
    videoElement.style.transform = mirrored ? 'scaleX(-1)' : 'none';
    canvasElement.style.transform = mirrored ? 'none' : 'scaleX(-1)';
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
        if (activeSource === 'webcam') await sendFrame();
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
