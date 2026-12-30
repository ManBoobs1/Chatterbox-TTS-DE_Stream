"""Measures what the listener notices: time to the first words, and gaps afterwards."""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

from .audio import wav_header

SAMPLE_RATE = 24000
WEATHER = (
    "Guten Morgen! Heute ist Dienstag, der 29.12.2026, es ist 07:30 Uhr. Aktuell sind es -2 °C bei "
    "85 % Luftfeuchtigkeit. Tagsüber wird es wechselnd bewölkt, die Höchstwerte liegen zwischen 3 und 5 °C. "
    "Der Wind weht schwach aus Nordwest mit 15 km/h. In der Nacht sinkt die Temperatur auf -4 °C.")


def analyse(arrivals: list[tuple[float, int]]) -> dict:
    """arrivals: (seconds since the request, bytes) per received piece of PCM.

    `smooth_start` is the earliest moment playback can start without a gap later on.
    """
    first = arrivals[0][0]
    smooth, played = first, 0.0
    for t, size in arrivals:
        smooth = max(smooth, t - played)
        played += size / 2 / SAMPLE_RATE
    return {"first_audio": first, "smooth_start": smooth, "total": arrivals[-1][0], "audio": played}


def run(url: str, text: str, voice: str | None) -> tuple[dict, bytes]:
    body = {"input": text, "response_format": "pcm"}
    if voice:
        body["voice"] = voice
    request = urllib.request.Request(f"{url}/v1/audio/speech", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start = time.perf_counter()
    arrivals, data = [], b""
    with urllib.request.urlopen(request, timeout=300) as response:
        while piece := response.read1(65536):
            arrivals.append((time.perf_counter() - start, len(piece)))
            data += piece
    return analyse(arrivals), data


def main() -> None:
    parser = argparse.ArgumentParser(description="Misst die Zeit bis zu den ersten Worten")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--voice")
    parser.add_argument("--text", default=WEATHER)
    parser.add_argument("-n", "--runs", type=int, default=10)
    parser.add_argument("--save", help="letzten Durchlauf als WAV speichern")
    args = parser.parse_args()

    results = []
    print(f"{'Lauf':>4} {'erste Worte':>12} {'ohne Lücken ab':>15} {'fertig':>8} {'Audio':>7}")
    for i in range(args.runs):
        try:
            result, data = run(args.url.rstrip("/"), args.text, args.voice)
        except urllib.error.HTTPError as e:
            sys.exit(f"Server meldet {e.code}: {e.read().decode(errors='replace')}")
        except urllib.error.URLError as e:
            sys.exit(f"Server nicht erreichbar: {e.reason}")
        results.append(result)
        print(f"{i + 1:>4} {result['first_audio'] * 1000:>9.0f} ms {result['smooth_start'] * 1000:>12.0f} ms "
              f"{result['total']:>6.1f} s {result['audio']:>5.1f} s")
    median = {k: statistics.median(r[k] for r in results) for k in results[0]}
    print(f"\nMedian: erste Worte nach {median['first_audio'] * 1000:.0f} ms, ohne Lücken abspielbar ab "
          f"{median['smooth_start'] * 1000:.0f} ms, {median['audio'] / median['total']:.1f}x Echtzeit")
    if args.save:
        with open(args.save, "wb") as f:
            f.write(wav_header(SAMPLE_RATE, len(data)) + data)


if __name__ == "__main__":
    main()
