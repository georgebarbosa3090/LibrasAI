# 🤟 LibrasAI — Assistente Inteligente de Conversação em Libras

Sistema de IA em tempo real para prática e aprendizado de Libras, com visão computacional (MediaPipe Holistic: mãos, corpo e rosto) e redes neurais recorrentes (LSTM + Attention).

> **Estado atual:** o repositório não traz dados nem modelo treinado. Antes de usar o reconhecimento, importe uma base universitária e/ou colete amostras e treine o modelo (passos abaixo).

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

### 1a. Importar uma base universitária (recomendado)

Baixe os vídeos no site oficial e extraia em uma pasta local. Os vídeos e os dados extraídos **não** vão para o Git (são dezenas de GB e cada base tem sua licença; cite as bases em trabalhos que as usarem).

| Base | Conteúdo | Onde obter |
|---|---|---|
| MINDS-Libras (UFMG), CC BY 4.0 | 20 sinais, 12 sinalizadores, ~1.150 vídeos, 65 GB em 12 zips | [Zenodo 2667329](https://zenodo.org/records/2667329) |
| V-LIBRASIL (UFPE), uso em pesquisa, sem redistribuição | 1.364 sinais, 3 sinalizadores, ~4.000 vídeos | [libras.cin.ufpe.br](https://libras.cin.ufpe.br/) / [IEEE DataPort](https://ieee-dataport.org/documents/v-librasil-new-dataset-signs-brazilian-sign-language-libras) |

**MINDS-Libras automático:** baixa do Zenodo, confere o MD5, importa e apaga cada zip, sem precisar dos 65 GB livres. Se for interrompido, rode de novo e ele continua.

```bash
python -m src.datasets.minds --dest C:/bases/MINDS              # todos os 12 sinalizadores
python -m src.datasets.minds --dest C:/bases/MINDS --signers 7,3   # só alguns
```

**Outras bases ou vídeos já baixados:**

```bash
# 1) confira como os nomes dos arquivos foram interpretados (não processa nada)
python -m src.datasets.importer C:/bases/MINDS --preset minds --dry-run

# 2) importe (Holistic em cada vídeo; use vários processos)
python -m src.datasets.importer C:/bases/MINDS --preset minds --workers 4

# V-LIBRASIL: confira o --dry-run e escolha o preset ou um --pattern próprio
python -m src.datasets.importer C:/bases/VLIBRASIL --preset arquivo --source vlibrasil --dry-run
python -m src.datasets.importer C:/bases/VLIBRASIL --preset arquivo --source vlibrasil --signs "oi,obrigado,casa"
```

| Preset | Sinal e sinalizador lidos de |
|---|---|
| `minds` | `01AcontecerSinalizador01-1.mp4` ou `6-01Acontecer_2RGB.mp4` |
| `pastas` | `<SINAL>/<video>` ou `<SINALIZADOR>/<SINAL>/<video>` |
| `arquivo` | `<SINAL>.mp4`, `<SINAL>_<n>.mp4`, com o sinalizador na pasta acima (ex.: `Articulador 1/Abacaxi.mp4`) |
| `--pattern` | regex própria com `(?P<sign>...)` e `(?P<signer>...)` |

Cada vídeo é espelhado, passa pelo Holistic, tem as pausas sem mãos do início e do fim cortadas e é reamostrado para 30 frames. Os nomes dos sinais são normalizados (`Maçã` vira `MACA`, `Bom dia` vira `BOM_DIA`), então bases diferentes somam amostras na mesma classe. Rodar de novo continua de onde parou.

> Os padrões de nome dos arquivos foram tirados da documentação pública das bases. Sempre confira com `--dry-run` antes de importar.

### 1b. Coletar amostras pela webcam

```bash
python -m src.capture.collector
```

Grave pelo menos **30 sequências por sinal**. O coletor pede um identificador de sinalizador e grava `data/raw/<SINAL>/webcam_<sinalizador>_<n>.npy`.

Todas as amostras, importadas ou coletadas, ficam registradas em `data/raw/manifest.csv` (arquivo, sinal, sinalizador, fonte). O sinalizador será usado na Fase 2 para validar com pessoas que o modelo nunca viu.

### 2. Treinar

```bash
python -m src.model.trainer              # opções: --epochs, --data, --out, --features
python -m src.model.trainer --features hands   # só mãos, para comparar
```

Gera em `models/`:

| Arquivo | Conteúdo |
|---|---|
| `libras_model.keras` | modelo treinado |
| `model_metadata.json` | classes, formato bruto, conjunto de features, threshold, acurácia, fontes |
| `training_history.png`, `confusion_matrix.png` | gráficos |

### 3. Executar

**Interface web (recomendada):**

```bash
uvicorn server:app --reload
```

Acesse `http://localhost:8000`. O MediaPipe Holistic roda no navegador e só os pontos (mãos, corpo e rosto) vão para o servidor. Enquadre rosto, ombros e mãos.

**Interface Streamlit (alternativa):**

```bash
streamlit run app.py
```

**Backend no Colab:** use `LibrasAI_Colab.ipynb` e abra o frontend com `?ws=wss://<endereco-ngrok>/ws/predict`.

---

## 🏗️ Arquitetura

```
Webcam / vídeo de base → espelhamento → MediaPipe Holistic → frame bruto (274 valores)
       → janela deslizante de 30 frames → WebSocket
       → normalização (src/features.py) → LSTM + Attention → softmax
       → suavização (3 de 5 janelas) → Intent Mapper → resposta na interface
```

Veja [libras-ai/ARCHITECTURE.md](libras-ai/ARCHITECTURE.md).

### Formato das features (`src/features.py`)

O formato é um só para coleta, treino, servidor, Streamlit e navegador.

- **Bruto (`holistic-raw-v1`, 274 valores por frame):** `[mão esquerda 63 | mão direita 63 | pose 27 | rosto 120 | aspecto 1]`.
  - Pose: nariz, orelhas, ombros, cotovelos e pulsos.
  - Rosto: 40 pontos de sobrancelhas, olhos, nariz, boca e contorno, para as expressões não manuais.
  - Aspecto: largura/altura da imagem, para que vídeos 16:9 e webcams 4:3 gerem a mesma geometria.
  - Parte ausente = zeros.
- **Regra de ouro:** o MediaPipe sempre recebe a imagem **espelhada**, seja webcam, vídeo de base ou navegador.
- **Normalizado (escolhido no treino):**
  - `holistic` (289, padrão): mãos relativas ao pulso, pose relativa aos ombros, posição das mãos no referencial do corpo e rosto relativo ao nariz.
  - `hands` (134): só as mãos.

O navegador recebe o layout do servidor (`landmarks.js`), então os índices não ficam duplicados. Se o formato mudar, a versão muda e o Predictor recusa modelos antigos.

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
├── frontend/                 # index.html, app.js, landmarks.js, styles.css
├── src/
│   ├── features.py           # Formato único de features e normalização
│   ├── capture/collector.py  # Coleta de amostras pela webcam
│   ├── datasets/             # Importação de bases em vídeo + manifesto
│   ├── detection/landmark_detector.py  # MediaPipe Holistic
│   ├── model/
│   │   ├── artifacts.py      # Caminhos de dados e modelo
│   │   ├── lstm_model.py     # Arquitetura LSTM + Attention
│   │   ├── trainer.py        # Treinamento
│   │   └── predictor.py      # Inferência
│   ├── dialog/intent_mapper.py
│   └── utils/helpers.py
├── data/raw/                 # amostras + manifest.csv (local, não versionado)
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
- [x] **Fase 1:** importação de bases universitárias (MINDS-Libras/UFMG, V-LIBRASIL/UFPE) e features de pose e rosto (MediaPipe Holistic)
- [ ] **Fase 2:** novo modelo, aumento de dados e avaliação com sinalizadores separados entre treino e validação
- [ ] **Fase 3:** LLM (glosas → português) e VLibras (português → Libras)
- [ ] **Fase 4:** redesenho profissional da interface

## 📄 Licença

MIT License. Desenvolvido para fins educacionais e de acessibilidade.
