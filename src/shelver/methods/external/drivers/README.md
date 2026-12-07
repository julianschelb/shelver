# Drivers of the Out-of-Process Methods

These scripts run inside the environment of a method (`shelver external setup <method>`), not in the
environment of Shelver. `shelver_driver.py` is the entry point: its `train` command trains a method,
keeps the epoch with the best dev hF1, saves the model and scores the development documents; its
`predict` command loads the saved model and scores new documents.

The folders `hill/`, `radar/`, `unidec/` and `matchxml/` hold the research drivers of the paper's
runs, with the changes that a saved model and a run on the CPU need. Their comments call the
checkout of the original code `third_party/<method>`; here it is the `code_dir` of the environment.
`hmc/` holds the evaluation code that the drivers import. `patches/` holds our patches to the
original code, and `requirements/` the versions of the paper's runs.
