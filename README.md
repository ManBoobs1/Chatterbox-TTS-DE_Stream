# Chatterbox TTS DE Stream

Deutsche Sprachausgabe mit eigener Stimme, die schon spricht, während sie noch rechnet.
[Chatterbox Multilingual V3](https://github.com/resemble-ai/chatterbox) läuft dafür auf
[vLLM](https://github.com/vllm-project/vllm), mit OpenAI-kompatibler API, Wyoming für Home Assistant und kleiner
Weboberfläche.

Auf einer RTX 3090 (Windows, WSL2) beginnt ein Wetterbericht von 30 Sekunden im Median nach 0,31 Sekunden und läuft
ohne Lücken durch. Belegt werden dabei bis zu 8 GB Grafikspeicher.

- **Streaming:** Das erste Audio kommt, sobald etwa eine halbe Sekunde Sprache erzeugt ist, nicht erst am Ende.
- **Eigene Stimme:** Audiodatei in den Ordner `voices` legen, fertig.
- **Deutsch:** Datum, Uhrzeit, Temperatur, Einheiten und Beträge werden ausgeschrieben, bevor das Modell sie liest.
  Aus `29.12., 07:30 Uhr, -2 °C` wird „neunundzwanzigster Dezember, sieben Uhr dreißig, minus zwei Grad Celsius“.

## Start mit Docker

Voraussetzungen: NVIDIA-Karte (empfohlen ab 12 GB), Docker mit GPU-Zugriff, rund 25 GB Plattenplatz.

```bash
git clone https://github.com/ManBoobs1/Chatterbox-TTS-DE_Stream.git
cd Chatterbox-TTS-DE_Stream
cp .env.example .env              # Karte und Standardstimme eintragen
cp /pfad/zu/meine-stimme.wav voices/
docker compose up -d --build
docker compose logs -f            # warten auf "Bereit. Stimmen: ..."
```

Der erste Start lädt mehrere GB Modelldaten von Hugging Face, danach liegen sie im Volume `chatterbox-data`.
Die Weboberfläche ist dann auf <http://localhost:8000>.

**Windows:** Docker Desktop mit WSL2 und ein aktueller NVIDIA-Treiber unter Windows reichen. Prüfen mit
`docker run --rm --gpus all ubuntu nvidia-smi`. Das Repo am besten innerhalb von WSL klonen.

**Unraid:** Plugin *Nvidia-Driver* installieren, dazu *Compose Manager* für `docker compose`. `nvidia-smi -L` zeigt
die Karten. Bei mehreren Karten in `.env` die UUID eintragen (`GPU=GPU-…`), die Nummern können sich ändern. Mit
`DATA_DIR=/mnt/user/appdata/chatterbox` liegen die Modelldaten im Appdata-Ordner.

## Geschwindigkeit messen

```bash
docker exec chatterbox chatterbox-bench            # Wetterbericht, 10 Durchläufe
```

- **erste Worte:** Zeit von der Anfrage bis zum ersten Audio.
- **ohne Lücken ab:** frühester Zeitpunkt, ab dem die Wiedergabe ohne Aussetzer durchläuft. Liegt er deutlich
  später, ist das erste Stück zu klein oder die Karte zu langsam.

Stellschrauben in `.env`, danach `docker compose up -d`:

| Variable | Standard | Wirkung |
|---|---|---|
| `CHATTERBOX_TURBO_DECODER` | 1 | Decoder von [Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo), der mit 2 Schritten auskommt. `0` nimmt den Decoder des Originals |
| `CHATTERBOX_CFM_STEPS` | 6 | Schritte des Original-Decoders, nur mit `CHATTERBOX_TURBO_DECODER=0`. Weniger ist schneller, kostet aber Qualität. Original: 10 |
| `CHATTERBOX_REFERENCE_SECONDS` | 6 | Genutzte Länge des Sprachsamples (3 bis 10), kürzer beschleunigt jedes Stück |
| `CHATTERBOX_FIRST_CHUNK_TOKENS` | 12 | Größe des ersten Stücks, 25 Tokens sind eine Sekunde |
| `CHATTERBOX_CHUNK_TOKENS` | 25 | Mindestgröße der weiteren Stücke |
| `CHATTERBOX_SEGMENT_CHARS` | 220 | Maximale Textlänge, die am Stück erzeugt wird |
| `CHATTERBOX_CFG_SCALE` | 0.5 | Wie streng sich das Modell an den Text hält |
| `CHATTERBOX_MAX_BATCH_SIZE` | 4 | Gleichzeitige Anfragen in T3, kleiner spart Speicher |
| `CHATTERBOX_CUDA_GRAPHS` | 1 | Schnellere Berechnung, dafür längerer Start und mehr Grafikspeicher |
| `CHATTERBOX_S3GEN_WEIGHTS` | s3gen.pt | Nur mit `CHATTERBOX_TURBO_DECODER=0`. `s3gen_v3.pt` ist ein neu trainierter Vocoder von Resemble, undokumentiert, zum Vergleichen |
| `CHATTERBOX_MODEL_REVISION` | `5bb1f6e…` | Geprüfter Stand des Modells auf Hugging Face, `main` nimmt immer den neuesten |

## Home Assistant

Der Container spricht neben der API auch das Wyoming-Protokoll auf Port 10200. In Home Assistant:

1. *Einstellungen → Geräte & Dienste → Integration hinzufügen → Wyoming Protocol*. Als Host die IP-Adresse des
   Rechners eintragen, auf dem der Container läuft, als Port `10200`. `localhost` geht nur auf demselben Rechner.
2. *Einstellungen → Sprachassistenten*, den Assistenten öffnen und unter *Text-zu-Sprache* „Chatterbox“ mit der
   gewünschten Stimme wählen. Ohne Auswahl gilt die Standardstimme.

Antworten eines Sprachmodells werden Satz für Satz gesprochen, während der Text noch entsteht. Neue Dateien in
`voices` erscheinen von selbst, spätestens nach dem Neuladen der Integration. Findet Home Assistant den Dienst
nicht, blockiert meist die Firewall des Rechners den Port. In `.env` ändert `WYOMING_PORT` den Port, `CHATTERBOX_WYOMING_PORT=0`
schaltet den Dienst ab. Er hat keine Anmeldung und gehört nicht offen ins Internet.

## API

`POST /v1/audio/speech`, kompatibel zu OpenAI. `pcm` und `wav` werden gestreamt, `mp3`, `opus`, `aac` und `flac`
kommen am Stück. PCM ist 16 Bit, 24 kHz, mono.

```bash
curl -N http://localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Es ist 14:30 Uhr bei 3 °C.", "voice": "meine-stimme", "response_format": "pcm"}' \
  | ffplay -autoexit -nodisp -f s16le -ar 24000 -
```

| Feld | Standard | |
|---|---|---|
| `input` | | Text |
| `voice` | Standardstimme | Dateiname in `voices` ohne Endung, oder `builtin` |
| `response_format` | `mp3` | `pcm`, `wav`, `mp3`, `opus`, `aac`, `flac` |
| `stream` | `true` | `false` liefert auch `pcm` und `wav` am Stück |
| `language` | `de` | außerdem ar, da, el, en, es, fi, fr, hi, it, ms, nl, no, pl, pt, sv, sw, tr |
| `exaggeration` | 0.5 | Ausdrucksstärke |
| `temperature`, `top_p`, `min_p`, `repetition_penalty`, `seed` | 0.8, 1.0, 0.05, 1.2, – | Werte des Originals |
| `normalize` | `true` | Zahlen und Einheiten auf Deutsch ausschreiben |

Außerdem: `GET /v1/audio/voices`, `GET /v1/models`, `GET /health` und `POST /v1/audio/normalize`, das zeigt,
was das Modell wirklich zu lesen bekommt. Die API hat keine Anmeldung und gehört nicht offen ins Internet.

## Wie es funktioniert

Der Text wird ausgeschrieben und in Abschnitte geteilt. T3, ein Llama-Modell auf vLLM, macht daraus 25 Sprach-Tokens
pro Sekunde Audio. S3Gen wandelt sie laufend in Ton um und blendet die Stücke über 160 ms ineinander. Hängt S3Gen
hinterher, werden die Stücke von selbst größer.

Gegenüber [vllm-chatterbox-stream](https://github.com/wuxuedaifu/vllm-chatterbox-stream), dem Ausgangspunkt:

- V3 statt des ersten Multilingual-Modells, mit dessen Tokenizer und Textaufbereitung.
- Die Steuerung durch den Text (Classifier-Free Guidance) rechnet jetzt beide Hälften mit eigenem Zwischenspeicher.
  Vorher landete nur die Hälfte mit Text im KV-Cache.
- Erzeugte Tokens bekommen die gelernten Positionen des Originals, die vorher fehlten.
- Der Decoder von Chatterbox Turbo ersetzt den des Originals und braucht 2 statt 10 Schritte.
- S3Gen läuft über aufgezeichnete CUDA-Graphen, das verkürzt die Zeit bis zum ersten Ton deutlich.
- Deutsche Textaufbereitung, Aufteilung in Abschnitte, Stimmen als Ordner, Weboberfläche, Wyoming, Messwerkzeug.

Bekannte Grenzen: vLLM ist auf 0.10.0 festgelegt, weil `models/t3/t3.py` in dessen Innenleben eingreift. Einen Filter
gegen erfundene Laute hat das Streaming nicht, nur eine Längengrenze pro Abschnitt. Das Original versieht seine
Ausgabe mit einem unhörbaren Wasserzeichen (Perth), dieses Projekt nicht.

## Tests

```bash
pip install -e '.[dev]' -c constraints.txt
git clone https://github.com/resemble-ai/chatterbox /tmp/chatterbox
CHATTERBOX_REFERENCE=/tmp/chatterbox pytest
```

Die Tests vergleichen Prompt, T3-Tokens und S3Gen mit dem Originalcode. Sie nutzen Zufallsgewichte und brauchen
weder GPU noch Modell. Ohne `CHATTERBOX_REFERENCE` werden die Vergleiche übersprungen.

## Lizenz

MIT, siehe [LICENSE](LICENSE). Verwendete Projekte und ihre Lizenzen stehen in [NOTICE](NOTICE). Klone nur Stimmen,
für die du die Erlaubnis hast.
