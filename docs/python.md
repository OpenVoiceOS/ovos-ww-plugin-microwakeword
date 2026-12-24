# Use from Python
<!-- agent-hint
covers: the plugin class, the engine class and how to read probabilities
source: ovos_ww_plugin_microwakeword/__init__.py, ovos_ww_plugin_microwakeword/inference.py
generated: no
verify: python3 docs/check_examples.py
see: detection.md
-->

This page is for code that uses the plugin without the OpenVoiceOS listener. The [README](../README.md#example) has a full example of the plugin class.

## The plugin class

`MicroWakeWordPlugin(key_phrase="okay nabu", config=None)` is the class that OpenVoiceOS loads. `config` takes the keys of a `hotwords` entry. When `config` is empty, the class reads the `hotwords` entry whose name is `key_phrase` in lower case. It does not change spaces to underscores, so pass `okay_nabu` for an entry with the name `okay_nabu`. When no entry matches, the class uses the default values.

| Method | Effect |
| :--- | :--- |
| `update(chunk)` | Processes a chunk of 16 kHz, 16-bit mono PCM bytes. |
| `found_wake_word()` | Returns `True` one time after a detection, then resets the engine. One `update()` call gives at most one detection, so pass short chunks and call this method after each one. |

## The engine class

`MicroWakeWordEngine(model_path, probability_cutoff=0.5, sliding_window_size=10, refractory_frames=40)` runs one model file. It does not download files.

| Method | Effect |
| :--- | :--- |
| `process_audio(pcm_bytes)` | Returns one probability for each inference that the audio completes. |
| `is_detected(pcm_bytes)` | Returns `True` at the first detection in the chunk. It drops the later probabilities of that chunk, so pass short chunks. |
| `reset(refractory=0)` | Clears the frontend, the window and the buffers, and sets the refractory count. |

## Read the probabilities

Make a raw audio file from a recording:

```bash
ffmpeg -i speech.wav -ar 16000 -ac 1 -f s16le audio.raw
```

Then print the highest probability of the recording. Give the path of a model file, for example a file from the [model cache](models.md#model-cache).

```python
from ovos_ww_plugin_microwakeword.inference import MicroWakeWordEngine

engine = MicroWakeWordEngine("okay_nabu.tflite")
with open("audio.raw", "rb") as audio:
    probabilities = engine.process_audio(audio.read())
print(max(probabilities, default=0.0))
```

A detection uses the average of a window. Thus a cutoff near the highest probability can miss the word.

---

[← Prev](detection.md) · [Home](index.md)
