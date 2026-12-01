# FutVision

Ferramenta pessoal de visão computacional para rever lances de jogos transmitidos na TV, com jogadores, times e bola marcados automaticamente.

> Estado: em construção (MVP, fatia 0). Ainda não analisa vídeos.

## Escopo do MVP

- Entrada: clipe curto (segundos a poucos minutos) da câmera principal de transmissão.
- Detecção de jogadores, goleiros, árbitros e bola com modelos pré-treinados (sem treino nem fine-tune).
- Tracking com ID persistente e separação dos jogadores em dois times por cor.
- Saída: vídeo anotado e dados estruturados (JSON Lines).
- CLI: `futvision analisar clipe.mp4` (a chegar na fatia 1).

Fora do MVP: linhas do campo, traves, radar 2D, eventos, jogo inteiro (cortes e replays), fine-tune, interface web e CI.

## Instalação

Requer Python 3.11 ou mais novo.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

O torch **não** é instalado automaticamente, porque a build certa depende da máquina. Escolha a sua em [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/):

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

## Onde colocar os clipes

Os vídeos **não entram no git** (direitos de transmissão). Coloque-os em `clips/` (a pasta existe, mas seu conteúdo é ignorado pelo git) ou numa pasta fora do repositório, como uma pasta do Google Drive, e passe o caminho na CLI. Os pesos dos modelos ficam em `weights/`, também ignorada.

Código e anotações golden (`golden/`) são versionados. Os clipes não.

## Testes

```powershell
pytest
```

## Licença

AGPL-3.0-or-later. O projeto usa o Ultralytics YOLO, que também é AGPL-3.0. Veja [LICENSE](LICENSE).
