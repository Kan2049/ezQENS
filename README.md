# ezQENS

ezQENS is a desktop application for fitting reduced quasielastic neutron
scattering (QENS) spectra. Import sample and resolution data, fit each Q
spectrum with an elastic line (δ), Lorentzians and an optional background, and
follow the linewidth (FWHM), relaxation time (τ) and elastic incoherent
structure factor (EISF) as a function of Q.

![Two models compared side by side across Q in AutoFit](docs/images/readme/autofit-compare.png)

## Highlights

- **Compare models side by side across Q.** In AutoFit, check several
  candidate models and fit each of them at every Q. Their fits and residuals
  appear next to each other, and their FWHM and EISF are plotted across Q.
- **See many parameters against Q at once.** The Parameter Viewer shows FWHM,
  τ and EISF together, and adds any other fitted parameter on request.

AutoFit's model recommendation is experimental in ezQENS 1.0. Use it as a
starting point, compare the models, and choose the best one yourself.

## Download

Download the latest version from the
[Releases page](https://github.com/Kan2049/ezQENS/releases/latest).

- **macOS**: Apple Silicon (M-series) Macs.
- **Windows**: 64-bit Windows 10 version 1903 or later.

## Documentation

- [User guide](docs/user_guide.md): getting started and everyday tasks.
- [Examples](examples/): synthetic C3 and C4 datasets used in the guide.

## Run from source

ezQENS needs Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run ezqens
```

The scientific core is the Python package `ezqens` and can also be used from
Python or Jupyter.

## Looking ahead

- **Global fitting across Q** with physical dynamics models, such as jump
  diffusion and rotational motion.
- **EISF geometry models** that turn the measured EISF into jump distances and
  rotation radii.
- **Structure-driven analysis**: read a molecular or crystal structure, work
  out the possible motions and geometries, and fit them globally across Q.
- **Temperature series** with Arrhenius analysis.
- **More data sources**, from facility HDF5/NeXus files to Mantid workspaces.

## AI assistance

ezQENS was developed with the help of AI coding assistants. The author directs
the work and is responsible for its scientific conventions and validation.

## License

See [LICENSE](LICENSE).
