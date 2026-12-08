# 🛡️ Sentinel-Trace — Busca Forense por Visão Computacional

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8s-111F68?style=for-the-badge&logo=ultralytics&logoColor=white)
![OpenVINO](https://img.shields.io/badge/Intel-OpenVINO-0071C5?style=for-the-badge&logo=intel&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![OSNet](https://img.shields.io/badge/ReID-OSNet--AIN-8A2BE2?style=for-the-badge)
![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-FF6F00?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.66-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-3-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

> Motor de busca forense sob demanda (*"alvo primeiro"*) para **Loss Prevention** em galpões e centros de distribuição logísticos, combinando **YOLOv8s (Intel OpenVINO)**, **ByteTrack**, **OpenCV**, **OSNet-AIN (Person Re-ID)**, calibração em **scikit-learn** e interface web em **Streamlit** rodando **100% localmente em CPU**.

🖥️ **Hospedagem & Execução:** **100% Local (*On-Premises / Privacy-by-Design*)** — `http://localhost:8501` *(Propositalmente **não** hospedado na Vercel ou nuvem pública para garantir sigilo operacional, conformidade com LGPD e processamento direto sobre vídeos CFTV sem tráfego externo.)*

---

## 🎯 Origem, Propósito & Estágio do Projeto

* **Por que foi idealizado:** Em centros de distribuição com **centenas de câmeras**, reconstruir o trajeto de uma pessoa consome horas de *playback* manual — e rastreadores tradicionais falham quando o indivíduo muda de câmera, passa atrás de estantes ou empurra carrinhos com oclusão parcial. O **Sentinel-Trace** nasce dessa vivência prática em operações logísticas e prevenção de perdas: o investigador informa *onde e quando* a pessoa surgiu, escolhe o alvo, e a IA rastreia câmera a câmera exibindo candidatos com explicabilidade até gerar o **laudo com rota cronológica**.
* **Por que esta stack:** Marca a expansão prática das minhas stacks de **C# / .NET / Web** para **Python, Visão Computacional, Machine Learning e Inteligência Computacional** — explorando inferência de baixa latência em CPU comum com **OpenCV**, **YOLOv8 + Intel OpenVINO**, **PyTorch (OSNet-AIN)**, **scikit-learn** e armazenamento local leve (**SQLite**).
* **Estágio atual & intenção:** **MVP / Fase 1.5 em validação ativa** com gravações reais de corredor de estoque (1080p e 4K em CPU Intel comum). O objetivo do projeto é evolução técnica contínua para uso investigativo/corporativo *on-premises* (com plano de validação em 10+ câmeras, homografia de piso e integração futura via plugin C# ao *Milestone Smart Client*), mantendo código e benchmarks abertos no portfólio sem exposição de dados reais.

---

## 📐 Arquitetura da Solução

```mermaid
flowchart LR
    V["📼 Acervo CFTV<br/>(MP4/AVI + Relógio OSD)"] --> M{"Movimento?"}
    M -- "não" --> X["Pula IA (~2 ms)"]
    M -- "sim" --> DET["🔍 YOLOv8s<br/>(Intel OpenVINO)"]
    DET --> TRK["🧵 ByteTrack<br/>(Tracklets por câmera)"]
    TRK --> TL["🖼️ Top-10 Recortes<br/>(Qualidade + Espaçamento)"]
    TL --> REID["🧠 OSNet-AIN<br/>(Embedding 512-d)"]
    REID --> CAL["🧮 Cosseno +<br/>Regressão Logística"]
    CAL --> UI["🙋 Interface Streamlit<br/>(Investigador ✅ / ❌)"]
    UI --> REP["📄 Laudo (.docx)"]
    UI -.-> K[("📚 Banco Conhecimento<br/>(Mapa + Calibração SQLite)")]
    K -. "sugere próximas câmeras" .-> V
```

---

## 🛠️ Tecnologias & Recursos Principais

### 👁️ Pipeline de Visão Computacional & ML (`core/`, `pipeline/`)
* **Detecção & Aceleração (`detector.py`):** **YOLOv8s (`8.4.182`)** exportado para **Intel OpenVINO (`2026.4`)** em entrada `1280×736` com fallback automático para **PyTorch (`yolov8s.pt`)**.
* **Rastreamento Intra-câmera (`warehouse_tracker.yaml`, `tracklet.py`):** **ByteTrack** ajustado para corredores, carrinhos e oclusões, selecionando apenas os **10 melhores recortes** (por nitidez, proporção corporal e espaçamento mínimo `≥ 0,4s`).
* **Re-Identificação Corporal (`reid.py`, `models/osnet_ain.py`):** **OSNet-AIN** (pesos `MSMT17`, licença MIT) gerando vetores de 512 dimensões sem usar reconhecimento facial.
* **Calibração, Atributos & Filtro (`matcher.py`, `motion.py`, `attributes.py`, `osd_clock.py`):** Regressão logística (`scikit-learn`) que aprende com pares da própria operação, filtro de movimento anti-tremor (~2 ms em miniatura `640 px`) e leitura automática do relógio OSD gravado no vídeo por templates (`osd_font.npz`) para sincronizar câmeras sem depender só de metadados de arquivo.

### 🖥️ Aplicação Web, Persistência & Perícia (`dashboard/`, `db/`, `utils/`)
* **Interface Investigativa (`dashboard/app.py` + `main.py`):** Fluxo guiado **Nova investigação → Localizar → É este ("alvo primeiro") → Caçada em rodadas ✅ / ❌ → Laudo**.
* **Persistência Isolada (`db/database.py`):** Um **SQLite** isolado por investigação (`casos/<caso>/sentinel.db`, com crops/dados biométricos protegidos) e um banco separado de topologia/calibração (`db/conhecimento.db`, sem imagens).
* **Geração de Laudo (`inspector.py`, `report_generator.py`):** Exporta relatório `.docx` (`python-docx`) com cronologia real, probabilidade calibrada, margem sobre concorrentes simultâneos e registro transparente de candidatos confirmados e rejeitados.

---

## 🧪 Benchmarks, Validação & Qualidade

Medido em hardware **CPU-only** (**Intel Core i5-11400F, 6 núcleos, sem GPU**), com três gravações reais de corredor logístico (câmera baixa 1080p, média 1080p e teto 4K):

| Camada / Métrica | Configuração / Escopo | Resultado Observado | Papel |
| --- | --- | --- | --- |
| **Detector OpenVINO** | `YOLOv8s` OpenVINO entrada `1280×736` vs PyTorch `1920` | **267 ms** (1080p) · **276 ms** (4K) · **56 pessoas** vs `605 ms` / 42 pessoas | ~2,2× mais rápido que PyTorch com maior recall em CPU |
| **Busca "Alvo Primeiro"** | 1 câmera, janela ±10 s | **~25 s** vs ~5,5 min na varredura completa | Processa apenas câmera e janela temporal investigadas |
| **Indexação de Acervo** | Leitura do relógio OSD (3 vídeos) | **4 s** inicial (`0,1 s` com cache `.sentinel_acervo.json`) | Elimina digitação manual de offset horário |
| **Validação Cross-Camera** | Pessoa-teste em 3 ângulos reais (1080p + 4K) | **Top-1 no ranking nas 3 câmeras** + cor correta de camisa | Separa identidades onde ResNet18 + cor confundia (~26%) |
| **Governança & Qualidade** | Separação `casos/` vs `db/` + `.gitignore` + `AGENTS.md` | Sem testes automatizados `pytest` ainda *(no roadmap)* | Isola vídeos/biométricos do código e protege limiares em `config/` |

---

## 🧠 Decisões Técnicas & Trade-offs (ADRs)

### 1. Estratégia "Alvo Primeiro" Sob Demanda vs. Varredura Contínua 24/7 (Stream em Todas as Câmeras)
- **Problema:** Processar continuamente centenas de câmeras de um galpão exige cluster de GPUs dedicado, espaço massivo para indexação de milhões de embeddings e alto consumo energético mesmo quando ninguém está investigando nada.
- **Alternativas consideradas:** *Pipeline* contínuo 24/7 indexando toda câmera em tempo real.
- **Decisão e motivo:** Inverti o fluxo para **busca forense sob demanda ("alvo primeiro")**: o investigador marca ponto de partida e janela (`±20s`), confirma o alvo (`"É este"`), e só então o sistema varre as câmeras vizinhas em janelas curtas (`-10s` a `+90s`), usando filtro de movimento e cache de trechos já lidos.
- **Trade-off:** A resposta não é pré-computada instantaneamente (leva ~25s por localização e ~1 min por rodada de 3 câmeras em CPU), em troca de **viabilidade financeira e operacional em um PC comum sem cluster de GPU**.

### 2. Inferência CPU com Intel OpenVINO vs. GPU Dedicada / PyTorch Puro
- **Problema:** Estações de trabalho corporativas em equipes de *Loss Prevention* raramente contam com placas NVIDIA dedicadas, e PyTorch puro a `1920px` levava `~605 ms/frame`.
- **Alternativas consideradas:** Exigir GPU CUDA dedicada ou reduzir demais a resolução perdendo pessoas pequenas no teto 4K.
- **Decisão e motivo:** Exporte o **YOLOv8s** para **Intel OpenVINO (`1280×736`)**, preservando detecção de pessoas distantes sem travar CPUs x86 comuns (`267 ms` em 1080p e `276 ms` em 4K).
- **Trade-off:** Etapa extra de exportação/conversão do modelo `.pt` para formato OpenVINO (`.xml`/`.bin`), em troca de **ganho de 2,2× em velocidade e mais detecções em CPU**.

### 3. Re-ID Corporal (OSNet-AIN + Top-K + Calibração) vs. Reconhecimento Facial / ResNet Simples
- **Problema:** Câmeras de galpão filmam de cima, de costas, em baixa resolução ou com bonés — reconhecimento facial falha na maior parte dos quadros e esbarra em restrições severas da LGPD.
- **Alternativas consideradas:** Reconhecimento facial (ArcFace/InsightFace) ou extrator genérico (`ResNet18` + histograma de cor).
- **Decisão e motivo:** Adotei **OSNet-AIN** (especializado em *Person Re-ID*) combinado a um seletor qualitativo **Top-10 crops** (recortes nítidos com distância mínima de `0,4s`), restrição física (o mesmo alvo não pode estar em dois rastros simultâneos da mesma câmera) e calibração logística via **scikit-learn**.
- **Trade-off:** Pessoas vestindo exatamente o mesmo uniforme sem variação visual forte exigem confirmação humana nas rodadas (*Human-in-the-loop*), em troca de **zero biometria facial, rastreamento de costas/lateral e redução drástica de falsos positivos**.

### 4. Arquitetura 100% Local (SQLite + Streamlit) vs. Nuvem Pública (Vercel / Cloud Storage / APIs)
- **Problema:** Imagens de CFTV internas de centros de distribuição contêm dados sensíveis e corporativos que **não** podem trafegar por servidores externos nem ficar em serviços gratuitos na nuvem.
- **Alternativas consideradas:** Separar Front-End na Vercel e subir API pesada com envio de vídeos para nuvem (AWS/GCP/Render).
- **Decisão e motivo:** Mantive toda a execução **100% local (*On-Premises*)** com **Streamlit** (`dashboard/app.py`), **SQLite** por investigação isolada (`casos/`) e empacotamento opcional em **Docker** com volumes locais — zero upload de vídeo fora da rede.
- **Trade-off:** Não possui URL pública hospedada para clique único na web como um SaaS, em troca de **privacidade total, latência zero de upload de vídeos em GB e adesão à LGPD desde o design**.

### 5. Leitura Direta do Relógio OSD (`osd_clock.py`) vs. Timestamps do Sistema de Arquivos / OCR Pesado
- **Problema:** Ao exportar MP4s do VMS (*Milestone Smart Client*), metadados do arquivo refletem a hora da exportação ou sofrem *drift* entre câmeras, invalidando a linha do tempo pericial.
- **Alternativas consideradas:** Digitar o horário manualmente em cada câmera ou rodar um OCR neural completo (`EasyOCR`/`PaddleOCR`) em todo frame.
- **Decisão e motivo:** Implementei leitura ultraleve baseada em moldes de dígitos (`config/osd_font.npz`) diretamente sobre a imagem + detecção exata do frame da virada de segundo (mais utilitário `utils.osd_learn` para reaprender a fonte de outras instalações).
- **Trade-off:** Caso o layout/fonte do relógio na câmera mude drasticamente, exige uma calibração inicial via `osd_learn`, em troca de **sincronização frame-accurate em milissegundos sem dependência de OCR pesado**.

---

## 🚀 Como Executar Localmente

### Opção 1 — 1 único comando com Docker
Suba a aplicação web completa em container isolado (sem instalar dependências manualmente na máquina):

> **Pré-requisito de mídia e pesos:** por segurança e tamanho, os vídeos CFTV (`data/`) e os pesos dos modelos (`models/`) ficam fora do Git. Antes ou depois de subir o container, adicione o peso `models/osnet_ain_x1_0_msmt17.pth` (veja comandos na Opção 2) e coloque os clipes `.mp4`/`.avi` em `data/`.

```bash
git clone https://github.com/MAD-Dcoder/Sentinel-Trace.git
cd Sentinel-Trace
docker compose up -d --build
```

* **Interface Web (Streamlit):** `http://localhost:8501`
* Os diretórios locais `./data`, `./casos`, `./db` e `./models` são montados automaticamente como volumes no container.

### Opção 2 — Ambiente local Python 3.12 (`venv`, Recomendado para CPU Intel / OpenVINO)
```bash
git clone https://github.com/MAD-Dcoder/Sentinel-Trace.git
cd Sentinel-Trace

python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate

pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

**Baixar e preparar os pesos de IA (fora do Git):**
```bash
# ReID — OSNet-AIN x1.0 (MSMT17, ~17 MB)
curl -L -o models/osnet_ain_x1_0_msmt17.pth "https://drive.usercontent.google.com/download?id=1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal&export=download&confirm=t"

# Detector YOLOv8s otimizado para CPU Intel (OpenVINO 1280x736)
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt').export(format='openvino', imgsz=(736,1280))"
```

**Iniciar a interface local ou na rede interna:**
```bash
python main.py            # http://localhost:8501
python main.py --rede     # Acessível na rede local pela porta 8501
```

---

## 🗺️ Estágio Atual, Roadmap & Privacidade / Limitações

* [x] **Fases 0 → 1.5 & Acervo OSD:** Busca "alvo primeiro", cache, filtro de movimento, OpenVINO 2,2× mais rápido, OSNet-AIN Top-K, leitura automática do relógio OSD e exportação `.docx`.
* [ ] **Próximos passos:** Suíte automatizada `pytest` (mocks de tracklets/matcher/OSD), validação formal multi-câmera (10+ câmeras com gabarito), homografia de piso entre câmeras sobrepostas e plugin **C# (.NET / MIP SDK)** direto no **Milestone Smart Client**.
* **Privacidade & Limitações Conhecidas:**
  * **Sem reconhecimento facial** e **sem nuvem** — decisão humana obrigatória (`✅`/`❌`) em todas as etapas; dados biométricos (`casos/`) e vídeos (`data/`) ficam isolados localmente e excluídos do Git.
  * **Licenciamento dos modelos:** `OSNet-AIN` (`MIT`) e `OpenVINO` (`Apache-2.0`); `YOLOv8` / `ByteTrack` via Ultralytics seguem `AGPL-3.0` (uso interno livre; distribuição comercial proprietária requer licença comercial ou substituição do detector).
