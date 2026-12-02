# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""scGPT's model code, vendored for the Trainium spike only.

``model.py``, ``dsbn.py`` and ``grad_reverse.py`` are copied unchanged from ``scgpt/model/``
in the scgpt 0.2.1 wheel (MIT licence, see ``LICENSE``); ``SOURCE.json`` records the wheel's
sha256 and each file's sha256, and ``tests/test_scgpt_trainium_spike.py`` checks them. The
``scgpt`` package itself cannot be installed on the Neuron image (it requires torch<2.2 and
Python<3.11), and the model files need only torch, numpy and tqdm.

Import ``scgpt_vendor.model`` directly. Nothing else from scgpt is vendored or imported.
"""
