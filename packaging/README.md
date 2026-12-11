# Desktop packaging

Build the macOS onedir app from the repository root with PyInstaller 6.22.3.

```sh
uv run --locked --with pyinstaller==6.22.3 pyinstaller packaging/ezqens.spec
```

The app is `dist/ezQENS.app`. Run the smoke check on a desktop session using the
native Qt platform. It reports success or failure through its exit status.
The macOS QtGui binary in the locked PySide6 wheel requires the native QtDBus
framework. The bundle excludes the QtDBus Python binding.

```sh
EZQENS_PACKAGING_SMOKE=1 dist/ezQENS.app/Contents/MacOS/ezQENS
```

Regenerate both platform icons from the approved SVG master with
`uv run --locked python packaging/generate_icons.py`.

## Windows

Run the Windows tests workflow manually on the release commit before tagging.

From the repository root in PowerShell, build the windowed onedir app:

```powershell
uv sync --locked
uv run --locked --with pyinstaller==6.22.3 pyinstaller packaging/ezqens.spec
```

Run the smoke check on a desktop session with the native Qt platform:

```powershell
Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
$env:EZQENS_PACKAGING_SMOKE = '1'
try {
    $smoke = Start-Process -FilePath 'dist/ezQENS/ezQENS.exe' -Wait -PassThru
    if ($smoke.ExitCode -ne 0) { throw "ezQENS smoke check failed: $($smoke.ExitCode)" }
} finally {
    Remove-Item Env:EZQENS_PACKAGING_SMOKE
}
```

Regenerate the Windows notices from the locked runtime environment:

```powershell
uv run --locked python scripts/generate_third_party_notices.py THIRD_PARTY_NOTICES-windows.txt
```

Keep the entire `dist/ezQENS/` directory together.

## Release archives

Use `ezqens.__version__` for `<version>`. Each zip contains one top-level
folder with the same name as the zip, without the `.zip` extension.

- `ezQENS-<version>-macOS-arm64.zip` contains `ezQENS.app`,
  `THIRD_PARTY_NOTICES-macos.txt`, `LICENSE`, and `examples/`. Assemble
  them in the top-level folder and run `ditto -c -k --keepParent <folder> <zip>`.
  Plain zip breaks the app bundle's symlinks and signature.
- `ezQENS-<version>-windows-x64.zip` contains the `ezQENS/` app directory,
  `THIRD_PARTY_NOTICES-windows.txt`, `LICENSE`, and `examples/` from the
  "Package Windows" artifact.
