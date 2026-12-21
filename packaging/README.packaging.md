# Lethe 0.1.0 - Windows packaging

Download: [Lethe-Setup-0.1.0.exe](https://github.com/R0U5/Lethe/releases/download/v0.1.0/Lethe-Setup-0.1.0.exe)

## Summary

- Stack: Python ML/GPU tool for abliteration. The installer does not freeze torch; it stages the source and uses `packaging/bootstrap.ps1` + `scripts/setup-env.ps1` to create an isolated `.venv` on first run.
- Launcher: `packaging/bootstrap.cmd` runs `bootstrap.ps1` with `-ExecutionPolicy Bypass` for that file only, creates/repairs the venv, installs the base project plus the `all` extra, verifies torch/transformers, and launches the web UI or passes CLI args through. `--version` prints the installed version; `--NoLaunch` prepares the environment only.
- Installer: Inno Setup 6.x, per-user install under `%LOCALAPPDATA%\Programs\Lethe`, no elevation, real uninstaller, same AppId for upgrades, `%APPDATA%` data preserved. `%LOCALAPPDATA%\Lethe` logs are also left alone; the app environment and program files are removed with the install.
- Validation: static checks pass here; the real Inno compile and full Windows install/upgrade/uninstall matrix are pending on the Windows host, so status is `build-draft`. Clean-VM has not been run; call it out when the matrix lands.
- Must supply: a code-signing certificate if you want to remove the SmartScreen warning; otherwise ship unsigned with this note. The repo has no real icon, so a 512px wordmark is used; approve it or send a 512+ PNG to swap. Network is required for torch/transformers and model weights; the tool itself is local.

## First run / GPU

- The installer stages the app; first launch of `bootstrap.cmd` creates `.venv` in the install dir, installs `torch` (CUDA when `nvidia-smi` is present, CPU-only when no GPU is found), installs `abliterate[all]` plus `transformers>=5.20,<5.21`, then launches the UI.
- Pass `-Cpu` to `bootstrap.cmd` for CPU-only; no arguments starts the UI. CLI pass-through: `bootstrap.cmd run --model ...` etc.
- First launch can take ~60 s warm (longer cold) because it creates the venv and installs torch/transformers. This is expected bootstrap behavior; the installer itself is quick.
- The venv is inside the install dir and is removed by uninstall. `%APPDATA%` and `%LOCALAPPDATA%\Lethe\logs` are not removed.

## SmartScreen / unsigned note

This installer is not code-signed (unless a signing certificate is supplied). Windows may show "Windows protected your PC" or a SmartScreen warning. If you trust the source, choose "More info" -> "Run anyway".

## Verify the download

```powershell
Get-FileHash .\Lethe-Setup-0.1.0.exe -Algorithm SHA256
```

Compare with `SHA256SUMS.txt` published with the release. The hash must match exactly. Installer hashes vary between builds by design (`builtUtc` and Inno timestamps); always verify against the exact `SHA256SUMS.txt`.

## Install / upgrade / uninstall

- Per-user install to `%LOCALAPPDATA%\Programs\Lethe` (no UAC prompt).
- In-place upgrade keeps the same AppId, rewrites `version.json`, and replaces program files.
- Remove from Settings -> Apps -> Installed apps. `%APPDATA%` and `%LOCALAPPDATA%\Lethe\logs` are preserved.
- Start Menu entry always created; Desktop shortcut optional (unchecked task).
- Launch from Start Menu, Desktop shortcut (if selected), or `packaging\bootstrap.cmd`.

## Logs and diagnostics

Logs: `%LOCALAPPDATA%\Lethe\logs\bootstrap.log`.

Run the installed `bootstrap.cmd --version` to verify the environment/entry point (exit 0 = OK).

## Requirements

Windows 10/11 x64. No developer tools or user-installed Python are required for normal use: the bootstrap finds Python 3.10+ and installs Python 3.12 via winget if absent. Network is required on first run for Python/torch/transformers and for model weights. GPU acceleration is optional; CPU works.

## Development launcher

The repo's source remains the development entry point (`pip install -e .`, `abliterate ...`). The packaged build uses `bootstrap.cmd` so end users do not need a pre-configured Python environment.