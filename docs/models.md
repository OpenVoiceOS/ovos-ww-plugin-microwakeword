# Models
<!-- agent-hint
covers: model selection, ESPHome model names, the hey_mycroft configuration, the model cache and custom models
source: ovos_ww_plugin_microwakeword/__init__.py, ovos_ww_plugin_microwakeword/inference.py
generated: no
verify: python3 docs/check_examples.py
see: detection.md
-->

This page tells you which model file the plugin loads and where it keeps the file. It also tells you what your own model needs.

## Model selection

The plugin selects the model in this order:

1. `model` is a URL that starts with `http`: the plugin downloads the file.
2. `model` is a path: the plugin loads that file. `~` means your home folder. A missing file raises `FileNotFoundError`.
3. `model` is not set: the plugin downloads a model from the ESPHome repository. `model_name` and `model_version` select the file.

Without `model_name`, the plugin uses the name of the `hotwords` entry, in lower case, with underscores for spaces.

## ESPHome models

| `model_name` | v1 | v2 |
| :--- | :--- | :--- |
| `okay_nabu` | yes | yes |
| `hey_jarvis` | yes | yes |
| `alexa` | yes | yes |
| `hey_mycroft` | no | yes |

`model_version` selects the address:

- v1: `https://github.com/esphome/micro-wake-word-models/raw/main/models/<model_name>.tflite`
- v2: `https://github.com/esphome/micro-wake-word-models/raw/main/models/v2/<model_name>.tflite`

The [ESPHome repository](https://github.com/esphome/micro-wake-word-models) holds these files and can change them. A name that the repository does not have makes the load fail.

## The hey mycroft model

`hey_mycroft` needs `model_version` 2. Use an entry name of your own, and set `model_name`:

```json
{
  "listener": {
    "wake_word": "hey_mycroft_mww"
  },
  "hotwords": {
    "hey_mycroft_mww": {
      "module": "ovos-ww-plugin-microwakeword",
      "model_name": "hey_mycroft",
      "model_version": 2,
      "probability_cutoff": 0.95,
      "sliding_window_size": 5,
      "listen": true
    }
  }
}
```

The default `mycroft.conf` of `ovos-config` has a `hey_mycroft` entry with a `model` key for another engine. OpenVoiceOS merges your entry with the default entry. If you use the name `hey_mycroft`, this plugin receives that `model` value. `model` has priority over `model_name`, so the plugin downloads a file that it cannot load.

The `probability_cutoff` and `sliding_window_size` in this example come from the ESPHome manifest of the model. The plugin default of `probability_cutoff` is much lower than this value. With the default, the model can wake on other speech. [Detection and tuning](detection.md#values-from-the-esphome-manifest) tells you where to find the values for another model.

## Model cache

The plugin keeps each downloaded file in `$XDG_DATA_HOME/microwakeword/`. Without `XDG_DATA_HOME`, the folder is `~/.local/share/microwakeword/`.

The file name is the first 12 characters of the SHA-256 hash of the URL, a hyphen, and the file name from the URL. Thus a v1 model and a v2 model of one phrase have different cache files.

The plugin downloads a file only when the cache does not have it. The download has a timeout of 60 seconds. To download a model again, delete its file.

## Your own model

Your model must be a microWakeWord streaming model in TFLite format.

- The input shape is `[1, stride, 40]`, where `stride` is the number of feature slices for one inference.
- The input type is `int8`.
- The plugin reads the first output value and converts it to a probability with the scale and zero point of the model.

The plugin raises `ValueError` when the input shape or the input type is different. The streaming state is inside the model, so the plugin keeps no state tensor.

Point `model` at your file:

```json
{
  "listener": {
    "wake_word": "my_wake_word"
  },
  "hotwords": {
    "my_wake_word": {
      "module": "ovos-ww-plugin-microwakeword",
      "model": "~/models/my_wake_word.tflite",
      "listen": true
    }
  }
}
```

---

[Home](index.md) · [Next →](detection.md)
