# 🤟 LibrasAI — Assistente Inteligente de Conversação em Libras

Sistema de IA em tempo real para prática e aprendizado de Libras, com visão computacional (MediaPipe) e redes neurais recorrentes (LSTM + Attention).

> **Estado atual:** o repositório não traz dados nem modelo treinado. Antes de usar o reconhecimento, colete amostras e treine o modelo (passos abaixo).

---

## 📋 Pré-requisitos

- **Python 3.11** (o TensorFlow 2.15 não suporta 3.12+)
- Webcam
- ~2 GB de espaço em disco

## 🚀 Instalação

```bash
cd libras-ai
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

Com [uv](https://docs.astral.sh/uv/): `uv venv --python 3.11 .venv` e `uv pip install -r requirements.txt`.

---

## 🎯 Fluxo de uso

Todos os comandos são executados dentro de `libras-ai/`.

### 1. Coletar amostras

```bash
python -m src.capture.collector
```

Grave pelo menos **30 sequências por sinal** (cada uma com 30 frames). Os arquivos ficam em `data/raw/<SINAL>/<n>.npy`, com formato `(30, 126)`.

### 2. Treinar

```bash
python -m src.model.trainer              # opções: --epochs, --data, --out
```

Gera em `models/`:

| Arquivo | Conteúdo |
|---|---|
| `libras_model.keras` | modelo treinado |
| `model_metadata.json` | classes, versão das features, threshold, acurácia |
| `training_history.png`, `confusion_matrix.png` | gráficos |

### 3. Executar

**Interface web (recomendada):**

```bash
uvicorn server:app --reload
```

Acesse `http://localhost:8000`. O MediaPipe roda no navegador e só os pontos das mãos vão para o servidor.

**Interface Streamlit (alternativa):**

```bash
streamlit run app.py
```

**Backend no Colab:** use `LibrasAI_Colab.ipynb` e abra o frontend com `?ws=wss://<endereco-ngrok>/ws/predict`.

---

## 🏗️ Arquitetura

```
Webcam → MediaPipe Hands (navegador) → frame bruto (126 valores)
       → janela deslizante de 30 frames → WebSocket
       → normalização (src/features.py) → LSTM + Attention → softmax
       → suavização (3 de 5 janelas) → Intent Mapper → resposta na interface
```

Veja [libras-ai/ARCHITECTURE.md](libras-ai/ARCHITECTURE.md).

### Formato das features (`src/features.py`)

O formato é um só para coleta, treino, servidor, Streamlit e navegador.

- **Bruto (126 valores por frame):** `[mão esquerda 63 | mão direita 63]`, sendo 21 pontos × (x, y, z) por mão, em coordenadas de imagem espelhada (visão selfie). Mão ausente = zeros.
- **Normalizado (134 valores por frame):** por mão, os pontos relativos ao pulso e divididos pelo tamanho da mão, mais a posição do pulso no quadro e um indicador de presença da mão.

Se o formato mudar, `FEATURE_VERSION` é incrementada e o Predictor recusa modelos antigos.

---

## 🤟 Vocabulário inicial do coletor

OI · OBRIGADO · BOM DIA · SIM · NÃO · AJUDA · EU · VOCÊ · APRENDER · LIBRAS

O modelo reconhece apenas os sinais para os quais você coletou amostras.

---

## 📁 Estrutura

```
libras-ai/
├── server.py                 # FastAPI: frontend + WebSocket de inferência
├── app.py                    # Interface alternativa (Streamlit)
├── frontend/                 # index.html, app.js, styles.css
├── src/
│   ├── features.py           # Formato único de features e normalização
│   ├── capture/collector.py  # Coleta de amostras pela webcam
│   ├── detection/hand_detector.py
│   ├── model/
│   │   ├── artifacts.py      # Caminhos de dados e modelo
│   │   ├── lstm_model.py     # Arquitetura LSTM + Attention
│   │   ├── trainer.py        # Treinamento
│   │   └── predictor.py      # Inferência
│   ├── dialog/intent_mapper.py
│   └── utils/helpers.py
├── data/raw/                 # (local, não versionado)
├── models/                   # (local, não versionado)
└── tests/
```

## 🧪 Testes

```bash
pytest
```

---

## 🚀 Roadmap

- [x] **Fase 0:** pipeline consistente de ponta a ponta (formato único de features, artefatos únicos, WebSocket robusto)
- [ ] **Fase 1:** integração com bases universitárias (V-LIBRASIL/UFPE, MINDS-Libras/UFMG) e features de pose e rosto
- [ ] **Fase 2:** novo modelo, aumento de dados e avaliação com sinalizadores separados entre treino e validação
- [ ] **Fase 3:** LLM (glosas → português) e VLibras (português → Libras)
- [ ] **Fase 4:** redesenho profissional da interface

## 📄 Licença

MIT License. Desenvolvido para fins educacionais e de acessibilidade.
