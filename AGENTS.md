# ovos-ww-plugin-microwakeword

An OpenVoiceOS wake-word plugin that runs microWakeWord TFLite streaming models. The entry point is `ovos-ww-plugin-microwakeword` in the group `opm.wake_word`.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_ww_plugin_microwakeword/__init__.py` | `MicroWakeWordPlugin`: configuration keys, model download and cache, `update()`, `found_wake_word()`. |
| `ovos_ww_plugin_microwakeword/inference.py` | `MicroWakeWordEngine`: audio frontend, inference, detection window, refractory period. |
| `ovos_ww_plugin_microwakeword/version.py` | Version block that the release workflow writes. |
| `test/test_unit.py` | Unit tests with a fake TFLite interpreter and the real audio frontend. |
| `test/test_e2e.py` | Tests with the `okay_nabu` v1 model and synthesized speech. |
| `docs/` | User documentation. `docs/check_examples.py` compares it with the source. |
| `.github/workflows/` | Calls to the reusable workflows of `OpenVoiceOS/gh-automations`. `conventional-label.yml` runs the `bcoe/conventional-release-labels` action instead. |

## Setup

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e '.[test]'
```

## Test and lint

| Command | Workflow that runs it |
| :--- | :--- |
| `.venv/bin/pytest test -v` | `build_tests.yml`, on the built package, with `ffmpeg` |
| `.venv/bin/python -m pytest test --cov=ovos_ww_plugin_microwakeword -v` | `coverage.yml` |
| `ruff check . --exclude _gh_automations` | `lint.yml` (install `ruff`; the `test` extra does not include it) |
| `python3 docs/check_examples.py` | none |

- `test/test_e2e.py` downloads a model when pytest imports it. It needs network access and `ffmpeg`. Its speech comes from `edge-tts`.
- The positive test in `test/test_e2e.py` skips when the model does not fire on the synthesized speech.
- To run without network access, give pytest the path `test/test_unit.py`.
- `opm-check.yml` checks that OVOS Plugin Manager finds the plugin, imports it and accepts its interface.
- `license_check.yml`, `pip_audit.yml`, `release-preview.yml` and `repo-health.yml` also run on pull requests.

## Rules that the tests enforce

`test/test_unit.py` checks these rules.

- A model input shape other than `[1, stride, 40]` raises `ValueError`.
- A model with a stride of 1 gets a 20 ms feature step. A model with a stride of 3 gets three 10 ms slices for each inference.
- The size of the audio chunks does not change the number of inferences.
- A long run of high probabilities gives one detection for each refractory period.
- `found_wake_word()` returns `True` one time, then resets the engine with the full refractory count.
- A v1 model and a v2 model with one file name have different cache files.

## Rules for changes

- Do not edit `version.py` or `CHANGELOG.md`. `release_workflow.yml` writes them when a pull request merges into `dev`.
- When you change a configuration key, a default or a signature, change the pages in the same commit. Then run `python3 docs/check_examples.py`.
