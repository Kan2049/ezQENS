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
