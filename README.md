# FTIRkit
A Python package to estimate crystal orientation and synthesis of principal axis spectra using polarized μ-FTIR data. FTIRkit is in beta and not yet released. There is, as yet, no installation guide or detailed documentation, apart from the documentation included with each function in the source code and that provided in the PROJECT_OVERVIEW.md file. You are welcome to explore it and use it at your own risk.

Currently the project has the following modules and layout:

```
FTIRkit/
├── pyproject.toml                 # package metadata (pip-installable)
├── src/
│   ├── ftirkit/
│   │   ├── __init__.py            # version + key re-exports
│   │   ├── transmittance_model.py # core physical model (Asimow et al. 2006)
│   │   ├── geometry.py            # coordinate transforms, grids, vector ops
│   │   ├── crystallography.py     # orientations, symmetry, misorientation
│   │   ├── spectrum_tools.py      # spectrum processing utilities
│   │   ├── principal_spectra.py   # principal-axis spectra synthesis
│   │   ├── synthetic.py           # synthetic FTIR data generation
│   │   ├── plots.py               # 3D visualisation
│   │   └── orientation/
│   │       ├── __init__.py
│   │       ├── common.py          # shared optimisation scaffolding
│   │       ├── lambda_method.py   # orientation from single-/multi-λ sections
│   │       └── spectrum_method.py # orientation from a full spectrum
│   └── deprecated/
│       ├── principal_spectra.py           # old linear synthesis
│       └── principal_spectra_nonlinear.py # old thickness-aware prototype
└── tests/
    ├── smoke_test.py                  # end-to-end runnable smoke test
    └── validate_principal_spectra.py  # ground-truth validation of synthesis
```


## **Citation guidelines**

If you have used the script, please consider citing the following paper:

> Lopez-Sanchez MA, Padrón-Navarta JA (2026) Recovering full crystallographic orientation in specimen coordinates from polarised μ-FTIR spectra. Contrib Mineral Petrol 181:81. https://doi.org/10.1007/s00410-026-02364-

By citing this paper, you are giving proper credit to the authors and acknowledging their work.

## **Requirements and installation**

FTIRkit requires **Python 3.10 or later** and depends on NumPy, SciPy, Pandas, ContourPy, and Matplotlib. FTIRkit requires the NumPy 2 generation of the scientific Python stack (mid-2024 or later).

In preparation.

## **PyRockWave wiki**

In preparation.

## **Example notebooks**

In preparation.

## **Funding**

European Research Council (ERC), Grant agreement ID: 101088573, https://doi.org/10.3030/101088573



> [!NOTE]
> _The information on this website and in the script documentation is provided without any warranty of any kind, either express or implied, and may include technical inaccuracies or typographical errors. The author reserves the right to make changes or improvements to the content of this website and the script documentation at any time without notice. The author is not responsible for the content of external links. Notebook content is licensed under the [Creative Commons Attribution licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) and code is licensed under the [GNU General Public License v3](https://www.gnu.org/licenses/gpl-3.0.en.html) unless otherwise noted._

_Hosted on GitHub Pages. This website was created with [Typora](https://typora.io/)_
