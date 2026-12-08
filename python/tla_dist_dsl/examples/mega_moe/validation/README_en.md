# MegaMoE Verification Tools

`frontend.py` / `backend.py`: tensor adaptation, fake arguments, workspace initialization, and result verification.
`dispatch_reference.py` / `combine_reference.py` / `reference.py`: CPU numerical references.
`runner.py`: Parses command-line parameters and executes device regression, offline IR export, or compile-only; called on demand by `mega_moe.py`.

Run parameters can be viewed with `python -m examples.mega_moe.mega_moe --help`.
The accuracy entry generates test data according to the rules of the DeepEP benchmark through `reference.make_inputs()`.
These tools may depend on the production operators; the production kernel modules do not load this package at import time and do not depend on tests.
