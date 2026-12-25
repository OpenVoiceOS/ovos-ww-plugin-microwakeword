# ovos-ww-plugin-microwakeword
<!-- agent-hint
covers: what the plugin does, how to install it, its configuration keys and one Python example
source: ovos_ww_plugin_microwakeword/__init__.py, ovos_ww_plugin_microwakeword/inference.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) wake-word plugin runs [microWakeWord](https://github.com/kahrendt/microWakeWord) TFLite streaming models. It can download models from the [ESPHome model repository](https://github.com/esphome/micro-wake-word-models). It also loads a model file of your own. Detection runs on the device that has the audio.

## Install

PyPI holds only prereleases of this package, so the install command allows them.

```bash
uv pip install --prerelease=allow ovos-ww-plugin-microwakeword
```

Install it in the environment that runs OpenVoiceOS, then restart OpenVoiceOS. The first load of a model from a URL needs internet access.

The TFLite runtime that the package installs depends on the platform.

| Platform | TFLite runtime |
| :--- | :--- |
| Linux x86_64 | `ai-edge-litert` |
| All other platforms | `tflite-runtime` |

PyPI has no `tflite-runtime` wheel for Linux on ARM with Python 3.12 or higher. It also has no wheel for macOS or Windows for a Python version that this package accepts. The install fails on those systems.

## Configuration

Add this to `~/.config/mycroft/mycroft.conf`:

```json
{
  "listener": {
    "wake_word": "okay_nabu"
  },
  "hotwords": {
    "okay_nabu": {
      "module": "ovos-ww-plugin-microwakeword",
      "listen": true
    }
  }
}
```

With this configuration, `okay_nabu` is the wake word in place of `hey_mycroft`. The plugin downloads the `okay_nabu` v1 model from the ESPHome repository.

- The name of the `hotwords` entry gives the model name when you set no `model_name` and no `model`.
- Write the name with underscores. The listener replaces spaces with underscores before it reads the entry, so a name with a space does not load.
- `listener.wake_word` makes the entry the main wake word, and the listener enables it. An extra wake word needs `"active": true`.
- Do not use the entry name `hey_mycroft` for this plugin. [Models](docs/models.md#the-hey-mycroft-model) gives the reason and the configuration.

Set these keys in the same `hotwords` entry.

| Key | Default | Effect |
| :--- | :--- | :--- |
| `model` | not set | Path of a `.tflite` file, or a URL that starts with `http`. It has priority over `model_name`. |
| `model_name` | the entry name | Name of a model in the ESPHome repository. |
| `model_version` | `1` | `2` selects the v2 models. Any other number selects the v1 models. |
| `probability_cutoff` | `0.5` | Probability, from 0 to 1, that the average must reach. A higher value gives fewer false wake-ups and more missed words. |
| `sliding_window_size` | `10` | Number of inferences in the average. |
| `refractory_frames` | `40` | Number of inferences that the plugin ignores after a detection. |

[Detection and tuning](docs/detection.md) tells you how to change the last three values. It also tells you which values to take from the ESPHome manifest of a model.

## Example

This script reads raw audio (16 kHz, 16-bit, mono) and prints `detected` for each detection.

```python
from ovos_ww_plugin_microwakeword import MicroWakeWordPlugin

plugin = MicroWakeWordPlugin("okay_nabu", {"model_name": "okay_nabu"})
with open("audio.raw", "rb") as audio:
    while chunk := audio.read(2560):
        plugin.update(chunk)
        if plugin.found_wake_word():
            print("detected")
```

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Models](docs/models.md) | How the plugin selects, downloads and keeps a model, and what your own model needs. |
| [Detection and tuning](docs/detection.md) | How audio becomes a detection, and which value to change. |
| [Use from Python](docs/python.md) | The plugin class, the engine class, and how to read probabilities. |
| [OVOS technical manual: wake-word plugins](https://openvoiceos.github.io/beta-technical-manual/wake-word-plugins/) | Wake-word entry types and the other wake-word plugins. |

## Credits

Developed by [TigreGótico](https://tigregotico.pt) for
[OpenVoiceOS](https://openvoiceos.org).

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

[Apache-2.0](LICENSE)
