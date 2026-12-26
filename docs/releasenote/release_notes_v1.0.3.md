### 💖 Support Our Work

Keep LeanType fast and independent. As a community-funded, open-source project, we rely on users like you to stay alive. If this plugin saves you time, consider backing us on [GitHub Sponsors](https://github.com/sponsors/LeanBitLab) or [Open Collective](https://opencollective.com/leanbitlab-org) or simply share it with a friend!

## Offline AI Plugin 1.0.3

### Changed
- **Faster corrections (#7)**: Text that the answer repeats from your input is written several words at a time. The model still chooses every word.
- **Faster next request (#8)**: The instructions at the start stay in memory between requests, so the model does not read them again each time.
- **Faster reading (#9)**: On phones where it helps, more processor cores read your text. Two cores always stay free.

### Fixed
- **Thoughts without an answer**: If a model only returns its thoughts, they no longer replace your text.
- **Speed after a reload (#9)**: The app thread that calls the model is no longer kept on a few cores after a request.

### Maintenance
- **Checked pull requests**: Unit tests and a debug build now run on every pull request.

### Download by Architecture

| Architecture | File | For |
|:---|:---|:---|
| arm64-v8a | `ai_plugin-arm64-v8a.apk` | Phones and tablets |
| x86_64 | `ai_plugin-x86_64.apk` | Emulators and x86 devices |

Import it in LeanType under `Settings → Plugins`. A model too large for the phone's memory can still make Android close the keyboard.
