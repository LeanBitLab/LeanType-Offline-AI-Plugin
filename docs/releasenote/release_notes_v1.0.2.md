### 💖 Support Our Work

Keep LeanType fast and independent. As a community-funded, open-source project, we rely on users like you to stay alive. If this plugin saves you time, consider backing us on [GitHub Sponsors](https://github.com/sponsors/LeanBitLab) or [Open Collective](https://opencollective.com/leanbitlab-org) or simply share it with a friend!

## Offline AI Plugin 1.0.2

### Added
- **Newer models (#3)**: The plugin now runs a current llama.cpp, so newer model families such as Gemma 4 can load, and each model's own chat format can be used when the keyboard supports it.
- **Stop and thinking support (#3)**: Generation can be cancelled, and a model's thoughts are kept out of the answer. Both need a keyboard version that asks for them.

### Changed
- **Stops after the answer (#3)**: The plugin no longer keeps generating after the corrected text, which made proofreading much faster in our tests.
- **CPU specific code (#3)**: The fastest code for the phone's processor is picked when the plugin starts.

### Fixed
- **Large models and low memory**: A model that does not fit in free memory is read from the file as needed instead of being loaded completely.
- **Errors during generation**: Fixed a memory leak when generation fails, and a case where one request could report another's error.

### Maintenance
- **Own native bridge (#3)**: llama.cpp is built from source as a submodule and replaces the llamacpp-kotlin library.

### Download by Architecture

| Architecture | File | For |
|:---|:---|:---|
| arm64-v8a | `ai_plugin-arm64-v8a.apk` | Phones and tablets |
| x86_64 | `ai_plugin-x86_64.apk` | Emulators and x86 devices |

Import it in LeanType under `Settings → Plugins`. A model too large for the phone's memory can still make Android close the keyboard.
