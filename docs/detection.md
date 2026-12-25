# Detection and tuning
<!-- agent-hint
covers: the audio pipeline, the detection rule, the refractory period and tuning
source: ovos_ww_plugin_microwakeword/inference.py, ovos_ww_plugin_microwakeword/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: python.md
-->

This page tells you how the plugin turns audio into a detection. It also tells you which value to change when detection is not good.

```mermaid
flowchart TD
    A["16 kHz, 16-bit mono PCM"] --> B["pymicro-features: 40 values per feature step"]
    B --> C["TFLite model: one probability for each group of stride slices"]
    C --> D{"Average of the last sliding_window_size probabilities<br/>reaches probability_cutoff?"}
    D -->|no| A
    D -->|yes| E["Detection, then refractory period"]
    E --> A
```

## Audio and features

The plugin accepts chunks of any length. It keeps the bytes that do not fill a feature step for the next chunk.

The audio frontend is `pymicro-features`, a wrapper of the TFLite Micro audio frontend. ESPHome uses the same frontend. The input shape of the model gives the stride and thus the step:

| Model | Stride | Feature step | One inference per |
| :--- | :--- | :--- | :--- |
| ESPHome v1 | 1 | 20 ms | 20 ms |
| ESPHome v2 | 3 | 10 ms | 30 ms |

A model with a stride above 1 gets a step of 10 ms.

The frontend reads 10 ms of audio in each call. For a model with a stride of 1, the plugin does not read the second 10 ms of each 20 ms chunk. This is an approximation of the 20 ms step of ESPHome.

## Detection rule

The plugin keeps the last `sliding_window_size` probabilities. A detection needs a full window with an average equal to or above `probability_cutoff`.

After a detection, the plugin ignores the next `refractory_frames` inferences. The default of `40` is 800 ms for a v1 model and 1.2 s for a v2 model.

When the listener reads the detection, the plugin clears the audio frontend, the window and its buffers. It also allocates the model tensors again. The refractory period starts again at its full length.

## Tuning

| Problem | Change |
| :--- | :--- |
| The assistant wakes on other speech. | Increase `probability_cutoff` or `sliding_window_size`. |
| The assistant does not hear the wake word. | Decrease `probability_cutoff` or `sliding_window_size`. |
| One spoken word gives two detections. | Increase `refractory_frames`. |

Change one value at a time. [Use from Python](python.md#read-the-probabilities) shows how to read the probabilities of a recording.

## Values from the ESPHome manifest

The plugin defaults are the same for every model. The plugin does not read the ESPHome manifest of a model. With values that are too low, a model wakes on other speech.

ESPHome gives a manifest for each model. Copy `sliding_window_size` and `probability_cutoff` from the manifest of your v2 model into your `hotwords` entry.

The defaults of these two keys are the manifest values of the `okay_nabu` and `hey_jarvis` v1 models. The manifest of the `alexa` v1 model gives a `probability_cutoff` of `0.66`. Set that value for the `alexa` v1 model.

---

[← Prev](models.md) · [Home](index.md) · [Next →](python.md)
