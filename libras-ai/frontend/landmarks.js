/*
 * LibrasAI — montagem do frame bruto no navegador.
 *
 * Espelha src/features.py (build_raw_frame). O servidor envia o layout
 * (índices de pose e rosto, limiar de visibilidade) na mensagem "status",
 * então os índices não são duplicados aqui.
 *
 * Ordem: [mão esquerda 63 | mão direita 63 | pose | rosto | aspecto 1]
 * Os resultados devem vir do MediaPipe Holistic rodando sobre a imagem
 * ESPELHADA (mesma regra do coletor Python e do importador de vídeos).
 */
(function (global) {
    'use strict';

    const HAND_LANDMARKS = 21;

    function putPoints(frame, offset, landmarks, indices, count, visibilityThreshold) {
        const n = indices ? indices.length : count;
        if (landmarks) {
            for (let k = 0; k < n; k++) {
                const lm = landmarks[indices ? indices[k] : k];
                if (!lm) continue;
                if (visibilityThreshold != null && lm.visibility != null &&
                    lm.visibility < visibilityThreshold) continue;
                const base = offset + k * 3;
                frame[base] = lm.x;
                frame[base + 1] = lm.y;
                frame[base + 2] = lm.z;
            }
        }
        return offset + n * 3;
    }

    function buildRawFrame(results, layout, aspect) {
        const frame = new Array(layout.raw_frame_size).fill(0);
        let o = 0;
        o = putPoints(frame, o, results.leftHandLandmarks, null, HAND_LANDMARKS);
        o = putPoints(frame, o, results.rightHandLandmarks, null, HAND_LANDMARKS);
        o = putPoints(frame, o, results.poseLandmarks, layout.pose_indices, 0,
                      layout.pose_visibility_threshold);
        o = putPoints(frame, o, results.faceLandmarks, layout.face_indices, 0);
        frame[o] = aspect > 0 ? aspect : 1;
        if (o + 1 !== layout.raw_frame_size) {
            throw new Error(`Layout incompatível: ${o + 1} != ${layout.raw_frame_size}`);
        }
        return frame;
    }

    function hasHands(results) {
        return Boolean(results.leftHandLandmarks || results.rightHandLandmarks);
    }

    const api = { buildRawFrame, hasHands };
    global.LibrasLandmarks = api;
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
