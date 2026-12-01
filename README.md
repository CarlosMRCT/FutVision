# FutVision

Ferramenta pessoal de visão computacional para rever lances de jogos transmitidos na TV, com jogadores, times e bola marcados automaticamente.

> Estado: em construção (MVP, fatia 1). Já detecta objetos e gera vídeo anotado. Ainda sem tracking nem times.

## Escopo do MVP

- Entrada: clipe curto (segundos a poucos minutos) da câmera principal de transmissão.
- Detecção de jogadores, goleiros, árbitros e bola com modelos pré-treinados (sem treino nem fine-tune).
- Tracking com ID persistente e separação dos jogadores em dois times por cor.
- Saída: vídeo anotado e dados estruturados (JSON Lines).
- CLI: `futvision analisar clipe.mp4`.

Fora do MVP: linhas do campo, traves, radar 2D, eventos, jogo inteiro (cortes e replays), fine-tune, interface web e CI.

## Instalação

Requer Python 3.11 ou mais novo.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Instale o torch **antes** do pacote, porque a build certa depende da máquina (se o torch já estiver instalado, o `pip install` do pacote não o troca). Escolha a sua em [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/):

- **PC com GPU NVIDIA** (ex.: GTX 1660 Super): build com CUDA.
- **Notebook sem GPU dedicada / Colab sem GPU**: build só-CPU.

Depois, instale o pacote:

```powershell
pip install -e ".[dev]"
```

### Conferir o ambiente

```powershell
futvision doctor
```

No PC com a GTX 1660 Super, para exigir que a build do torch reconheça a placa e que um tensor de teste rode nela:

```powershell
futvision doctor --gpu "1660 SUPER"
```

O comando sai com código 1 se a GPU não for reconhecida ou o tensor de teste falhar.

## Uso

```powershell
futvision modelos                        # lista os modelos conhecidos
futvision baixar-pesos coco-yolo26n      # baixa os pesos para weights/
futvision analisar clips\lance.mp4       # gera saidas\lance\
futvision analisar clips\lance.mp4 --max-frames 100   # amostra rápida na CPU
```

Saída em `saidas/<nome do clipe>/` (ignorada pelo git):

- `detections.jsonl`: primeira linha é o cabeçalho (versão do esquema, dispositivo, hash do vídeo, modelo, hash dos pesos e parâmetros), depois uma linha por frame com as detecções (`player`, `goalkeeper`, `referee`, `ball`, confiança e caixa em pixels).
- `anotado.mp4`: o clipe com as caixas desenhadas.

Opções úteis de `analisar`: `--modelo`, `--dispositivo auto|cpu|cuda`, `--conf`, `--imgsz`, `--saida`.

Notas:

- Os pesos são arquivos pickle do PyTorch, e carregá-los executa código. Por isso só são baixados pelo comando explícito `baixar-pesos`, e o hash fica registrado em cada análise.
- A inferência roda sempre em FP32, para dar o mesmo resultado em CPU e CUDA.
- O envio de estatísticas de uso do Ultralytics (`sync`) é desligado ao carregar o modelo.

## Onde colocar os clipes

Os vídeos **não entram no git** (direitos de transmissão). Coloque-os em `clips/` (a pasta existe, mas seu conteúdo é ignorado pelo git) ou numa pasta fora do repositório, como uma pasta do Google Drive, e passe o caminho na CLI. Os pesos dos modelos ficam em `weights/`, também ignorada.

Código e anotações golden (`golden/`) são versionados. Os clipes não.

## Testes

```powershell
pytest
```

## Licença

AGPL-3.0-or-later. O projeto usa o Ultralytics YOLO, que também é AGPL-3.0. Veja [LICENSE](LICENSE).
