#!/usr/bin/env python3
"""Origin Power inference service entry point.

This is the single, explicit entry point for starting the full inference
service.  It launches the vLLM OpenAI-compatible HTTP server (the same server
that backs ``vllm serve``), so all serving features of this repository --
continuous batching, paged attention, prefix caching, speculative decoding,
quantization, disaggregated prefill/decode, data/expert parallelism and the
custom model/kernel implementations -- are available through this entry.

Usage::

    python serve.py --model /path/to/model --host 0.0.0.0 --port 8000

        python serve.py /path/to/model --tensor-parallel-size 8

    python serve.py --help

Every argument is forwarded to the ``vllm serve`` subcommand; see
``vllm/entrypoints/cli/serve.py`` for the full option set.  The OpenAI
compatible API is served at ``/v1`` by ``vllm/entrypoints/openai/api_server.py``.
"""

from __future__ import annotations

import sys


def main() -> None:
    # Import lazily so `--help` stays responsive and dependency errors are
    # reported from the normal vLLM CLI path.
    from vllm.entrypoints.cli.main import main as vllm_cli_main

    argv = sys.argv[1:]
    if not argv or argv[0] != "serve":
        argv = ["serve", *argv]
    sys.argv = [sys.argv[0], *argv]
    vllm_cli_main()


if __name__ == "__main__":
    main()
