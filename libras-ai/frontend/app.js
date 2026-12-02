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

    ws.onopen = () => setConnection(true);

    ws.onclose = () => {
        setConnection(false);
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

function setConnection(connected) {
    wsStatus.dataset.state = connected ? 'on' : 'off';
    wsStatus.querySelector('.status-text').textContent = connected ? 'Conectado' : 'Desconectado';
}

function handleStatus(data) {
    if (data.sequence_length) sequenceLength = data.sequence_length;
    if (!data.layout || data.layout.raw_format !== EXPECTED_RAW_FORMAT) {
        layout = null;
        showBanner(['Servidor e página em versões diferentes. Atualize o servidor e recarregue a página.']);
        return;
    }
    layout = data.layout;
    resetBuffer(false);
    if (data.model_loaded) {
        modelBanner.hidden = true;
    } else {
        showBanner([
            'Nenhum modelo treinado. Importe uma base com ',
            { code: 'python -m src.datasets.importer' }, ' ou colete amostras com ',
            { code: 'python -m src.capture.collector' }, ' e treine com ',
            { code: 'python -m src.model.trainer' },
            '. A detecção funciona, mas os sinais ainda não são reconhecidos.',
        ]);
    }
}

// parts: textos e {code: '...'}; montado com textContent (sem HTML)
function showBanner(parts) {
    modelBanner.replaceChildren(...parts.map((part) => {
        if (typeof part === 'string') return document.createTextNode(part);
        const code = document.createElement('code');
        code.textContent = part.code;
        return code;
    }));
    modelBanner.hidden = false;
}

function formatSign(label) {
    return label.replace(/_/g, ' ');
}

function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
}

function percent(value) {
    return `${Math.round(value * 100)}%`;
}

function meter(value) {
    const track = el('div', 'meter-track');
    const fill = el('div', 'meter-fill');
    fill.style.width = percent(Math.max(0, Math.min(1, value)));
    track.append(fill);
    return track;
}

function handlePrediction(data) {
    totalPredictions++;
    metricTotal.textContent = `${totalPredictions} ${totalPredictions === 1 ? 'análise' : 'análises'}`;

    const top = data.top || [];
    const parts = [];
    if (data.label) {
        parts.push(el('p', 'sign-label', formatSign(data.label)));
        const row = el('div', 'meter');
        row.append(meter(data.confidence), el('span', null, `${percent(data.confidence)} de confiança`));
        parts.push(row);
    } else {
        parts.push(el('p', 'sign-label is-uncertain', 'Sinal não identificado'));
    }

    const others = top.filter(([name]) => name !== data.label).slice(0, 3);
    if (others.length) {
        const list = el('ul', 'alternatives');
        list.setAttribute('aria-label', data.label ? 'Outras possibilidades' : 'Mais prováveis');
        for (const [name, value] of others) {
            const item = el('li');
            item.append(el('span', 'alt-name', formatSign(name)), meter(value), el('span', 'alt-value', percent(value)));
            list.append(item);
        }
        parts.push(list);
    }
    signPanel.replaceChildren(...parts);

    if (data.committed && data.label) {
        const sign = formatSign(data.label);
        currentContext.push(sign);
        updatePhrase();
        addChatMessage(sign, data.response || '', 'sign');
    }
}

function updatePhrase() {
    const empty = currentContext.length === 0;
    currentContextText.classList.toggle('is-empty', empty);
    currentContextText.textContent = empty
        ? 'Os sinais confirmados aparecem aqui.'
        : currentContext.join(' ');
}

function addChatMessage(title, text, kind) {
    const msg = el('div', `chat-message chat-${kind}`);
    msg.append(el('span', 'chat-author', title));
    if (text) msg.append(el('p', 'chat-text', text));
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

const detectionItems = {
    hands: metricHands.querySelector('[data-part="hands"]'),
    face: metricHands.querySelector('[data-part="face"]'),
    pose: metricHands.querySelector('[data-part="pose"]'),
};

function updateDetection(results) {
    const nHands = (results.leftHandLandmarks ? 1 : 0) + (results.rightHandLandmarks ? 1 : 0);
    detectionItems.hands.textContent = nHands === 2 ? 'Duas mãos' : nHands === 1 ? 'Uma mão' : 'Mãos';
    detectionItems.hands.classList.toggle('on', nHands > 0);
    detectionItems.face.classList.toggle('on', Boolean(results.faceLandmarks));
    detectionItems.pose.classList.toggle('on', Boolean(results.poseLandmarks));
}

function onResults(results) {
    statusOverlay.hidden = true;

    canvasElement.width = mirrorCanvas.width;
    canvasElement.height = mirrorCanvas.height;
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    updateDetection(results);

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

function setSourceButtons() {
    for (const [btn, source] of [[btnWebcam, 'webcam'], [btnVideo, 'video']]) {
        const active = activeSource === source;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
    }
}

btnWebcam.addEventListener('click', () => {
    if (activeSource === 'webcam') return;
    activeSource = 'webcam';
    setSourceButtons();
    videoElement.removeAttribute('src');
    videoElement.controls = false;
    setMirrored(true);
    resetBuffer(true);
    startCamera();
});

btnVideo.addEventListener('click', () => {
    activeSource = 'video';
    setSourceButtons();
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
    updatePhrase();
    resetBuffer(true);
});

$('chat-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const text = aiChatInput.value.trim();
    if (!text) return;
    addChatMessage('Você', text, 'user');
    send({ type: 'chat', text, context: currentContext.join(' ') });
    aiChatInput.value = '';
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
    statusOverlay.textContent = 'Carregando câmera e modelo de detecção…';
    camera.start().catch((err) => {
        statusOverlay.textContent =
            'Não foi possível acessar a câmera. Verifique a permissão do navegador ou use um arquivo de vídeo.';
        console.error(err);
    });
}

setMirrored(true);
startCamera();
connectWebSocket();
