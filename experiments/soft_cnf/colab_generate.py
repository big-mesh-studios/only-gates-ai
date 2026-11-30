#!/usr/bin/env python3
"""Colab driver for ``cnf_generate.py``.

Usage::

    colab upload -s cnfgen experiments/soft_cnf/cnf_generate.py /content/cnf_generate.py
    colab exec -s cnfgen -f experiments/soft_cnf/colab_generate.py \
      --env ARGS='["--mode","gan","--decoder","cnf","--epochs","30"]'

The JSON list is passed straight through to the script's argparse.
"""

from __future__ import annotations

import importlib
import json
import os
import sys

sys.path.insert(0, "/content")

import cnf_generate as g  # noqa: E402

importlib.reload(g)

sys.argv = ["cnf_generate.py"] + json.loads(os.environ.get("ARGS", "[]"))
g.main()
