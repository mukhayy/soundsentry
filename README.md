# SoundSentry

> AI safety layer for noise-cancelling headphones — detects sirens, horns, and trains in real time.

Noise-cancelling headphones block the sounds that keep people safe on roads. SoundSentry runs entirely on-device using Gemma 4 via Ollama. It listens, classifies danger sounds, estimates urgency and direction, and fires an alert — no cloud, no subscription, no privacy concerns.

---

## Architecture

```
Microphone (stereo)
    → Audio Features      extract frequency, energy, spectral shape
    → Direction Detector  ITD + ILD → left / right / front / rear
    → Pre-filter          safe sounds never reach Gemma (~90% blocked)
    → Gemma 4 via Ollama  classify sound type, urgency, alert message
    → Alert System        print alert to terminal
```

---

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com) installed and running
- Gemma 4 pulled: `ollama pull gemma4:e2b`
- A microphone

---

## Installation

```bash
git clone https://github.com/yourname/soundsentry.git
cd soundsentry
pip install -r requirements.txt
```

---

## How to Run

**Live microphone — real-time classification:**
```bash
python scripts/run_live.py --ollama --verbose
```

**Simulate test scenarios (no mic needed):**
```bash
python scripts/simulate.py
```

**Classify a single description:**
```bash
python scripts/classify_one.py --description "loud rising siren sound"
```

---

## Example Output

```
SoundSentry — On-device Audio Safety

✓ Gemma 4 ready — Ollama (local)
✓ Microphone capture ready (stereo)
✓ Direction detector ready (ITD + ILD)

Listening... (Ctrl+C to stop)

🚨  SIREN         ◀ LEFT        ████░  4/5  → Step aside — emergency vehicle on your left.
📣  HORN          ▲ FRONT       ███░░  3/5  → Stop and look. Vehicle ahead.
🚂  TRAIN         ▲ FRONT       █████  5/5  → Stop immediately. Train warning ahead.
```

---

## Project Structure

```
soundsentry/
├── soundsentry/
│   ├── audio_capture.py      mic input, stereo streaming
│   ├── audio_features.py     librosa feature extraction
│   ├── direction_detector.py GCC-PHAT ITD + ILD
│   ├── prefilter.py          heuristic gate before Gemma
│   ├── gemma_classifier.py   Gemma 4 via Ollama
│   ├── alert_system.py       terminal alert display
│   └── pipeline.py           main loop
├── scripts/
│   ├── run_live.py           live mic pipeline
│   ├── simulate.py           test scenarios
│   └── classify_one.py       single description test
└── requirements.txt
```

---

## Licence

Apache 2.0
