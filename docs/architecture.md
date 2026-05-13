# SoundSentry — Architecture

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SAFEEAR PIPELINE                             │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐          │
│  │ MicCapture   │───▶│ AudioFeatures│───▶│  PreFilter   │          │
│  │              │    │              │    │              │          │
│  │ sounddevice  │    │ librosa      │    │ Heuristics   │          │
│  │ 44.1kHz      │    │ FFT / HRTF  │    │ <1ms         │          │
│  │ stereo       │    │ ~10ms        │    │              │          │
│  └──────────────┘    └──────────────┘    └──────┬───────┘          │
│                                                  │                  │
│                                         95% of   │ 5% suspicious   │
│                                         chunks   │ sounds          │
│                                         dropped  ▼                  │
│                                          ┌──────────────┐          │
│                                          │ GemmaClassify│          │
│                                          │              │          │
│                                          │ Gemma 4 E2B  │          │
│                                          │ via Ollama   │          │
│                                          │ ~200-500ms   │          │
│                                          └──────┬───────┘          │
│                                                 │                  │
│                                                 ▼                  │
│                                          ┌──────────────┐          │
│                                          │ AlertSystem  │          │
│                                          │              │          │
│                                          │ Terminal     │          │
│                                          │ [Haptic P2]  │          │
│                                          │ [NC off P2]  │          │
│                                          └──────────────┘          │
└─────────────────────────────────────────────────────────────────────┘
```

## Key Design Decisions

### 1. Feature Description → Gemma (not raw audio → Gemma)

Gemma 4 E2B supports native audio, but for Phase 1 we convert audio to
a natural language feature description first:

**Why:**
- Much faster (~200ms vs ~800ms for audio inference on E2B)
- More explainable — we can log exactly what Gemma was told
- Works in simulation without real audio hardware
- Easier to tune the prompt without changing audio code
- Same pipeline works for future on-device audio input in Phase 2

**Trade-off:**
- We lose raw waveform detail Gemma could use directly
- Feature extraction is an extra step

### 2. Pre-filter is mandatory

Without the pre-filter, Gemma would run every 500ms = 2 calls/second = battery drain.
The pre-filter passes only ~5% of chunks to Gemma, preserving battery and reducing
latency on the critical path.

### 3. Stereo capture from day 1

Even though Phase 1 doesn't use directional detection, stereo audio is captured.
Phase 2 will add HRTF (Head-Related Transfer Function) to calculate which side a
sound is coming from using the time difference between left and right channels.

### 4. Ollama for on-device inference

Ollama is the simplest way to run Gemma 4 E2B locally:
```
ollama pull gemma4:e2b
ollama serve
```
It handles quantization, CPU/GPU dispatch, and memory management automatically.

Alternative: HuggingFace Transformers with `google/gemma-4-e2b-it`

### 5. JSON-structured output

Gemma is prompted to return strict JSON. This is parsed and validated by Pydantic.
If Gemma returns malformed JSON, it's caught and logged without crashing the pipeline.

## Latency Budget (Target: <500ms total)

| Step               | Target   | Notes                              |
|--------------------|----------|------------------------------------|
| Audio capture      | ~500ms   | Chunk duration (tunable)           |
| Feature extraction | <10ms    | librosa FFT operations             |
| Pre-filter         | <1ms     | Simple arithmetic rules            |
| Gemma inference    | ~200ms   | E2B on Apple M2/modern CPU         |
| Alert dispatch     | <5ms     | Terminal print / haptic trigger    |
| **Total**          | **~715ms** | Room to optimise                 |

For true real-time response, Gemma inference is the bottleneck.
Options to reduce:
- Use a dedicated tiny classifier (YAMNet) as first-pass; only complex cases go to Gemma
- Reduce context window (fewer tokens in system prompt)
- Use Gemma E2B with GPU acceleration (Ollama handles this automatically)

## Phase 2 — What's Needed

### Directional Detection (HRTF)
```python
# Time difference between left and right channel
itd = cross_correlate(chunk.left, chunk.right)
direction_degrees = arcsin(itd * speed_of_sound / ear_separation)
```

### Haptic Alert
- Bluetooth connection to headphone SDK
- Sony: Headphones Connect SDK
- Bose: Bose Connect API
- Apple: No public SDK (requires MFi certification)

### NC Cutoff
- Most headphones don't expose NC control via Bluetooth AVRCP
- Requires manufacturer SDK partnership OR dedicated hardware
- Workaround: Play loud ambient sound in transparency mode

## Directory Structure

```
soundsentry/
├── soundsentry/
│   ├── audio_capture.py      Mic streaming (sounddevice)
│   ├── audio_features.py     Feature extraction (librosa)
│   ├── prefilter.py          Fast heuristic gate
│   ├── gemma_classifier.py   Gemma 4 E2B classification
│   ├── alert_system.py       Alert dispatch + Phase 2 stubs
│   └── pipeline.py           Main loop
├── scripts/
│   ├── simulate.py           Test without mic
│   ├── run_live.py           Live mic
│   └── classify_one.py       One-shot CLI
├── tests/
│   └── test_classifier.py    Unit + integration tests
└── docs/
    └── architecture.md       This file
```
