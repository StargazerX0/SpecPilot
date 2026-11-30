"""CPU regression for the pass-level timing fields written by the benchmark CLI."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bench


def fixture_pass(client, items, concurrency, sampling=None, label="p0"):
    if label.startswith("w"):
        return [], 99.0
    item = items[0]
    row = dict(id=item["id"] + "#t0", suite=item["suite"], category="test", turn=0,
               level=item.get("load_level"), difficulty=None, history="none", input_sha256=bench.ids_sha256([1]),
               prompt_tokens=1, completion_tokens=100, latency_s=1.0, spec_verify_ct=0, accept_len=None,
               finish_reason="length", server_e2e_s=1.0, t_start=0.0, t_end=1.0,
               input_ids=[1], output_ids=[7] * 100, text="test")
    repeat = int(label[1:].split("c")[0])
    seconds = {1: 2.0, 2: 3.0}[concurrency] * (repeat + 1)
    return [row], seconds


def run_fixture(levels, repeats):
    item = {"id": "sample", "suite": "test", "turns": ["hello"]}
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp) / "result.json"
        args = ["bench", "--tag", "test", "--out", str(out), "--repeats", str(repeats),
                "--no-full-warmup", "--min-requests-per-slot", "0"]
        if levels:
            args += ["--levels", levels]
        with patch.multiple(bench, Client=Mock(), load_items=lambda _: [item], run_pass=fixture_pass,
                            GpuMemSampler=lambda _: contextlib.nullcontext(SimpleNamespace(peak=0)),
                            server_info=lambda _: {}), patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            bench.main()
        return json.loads(out.read_text())


class TestPassWallTime(unittest.TestCase):
    def test_multiple_levels(self):
        for repeats in (1, 2):
            with self.subTest(repeats=repeats):
                record = run_fixture("1,2", repeats)
                self.assertEqual(record["pass_wall_s"], [5.0, 10.0][:repeats])
                self.assertEqual(record["pass_wall_tok_s"], [40.0, 20.0][:repeats])
                self.assertEqual(record["per_level"]["1"]["pass_wall_s"], [2.0, 4.0][:repeats])
                self.assertEqual(record["per_level"]["2"]["pass_wall_s"], [3.0, 6.0][:repeats])

    def test_single_load_level_and_plain_concurrency(self):
        for levels in ("1", None):
            with self.subTest(levels=levels):
                record = run_fixture(levels, 2)
                self.assertEqual(record["pass_wall_s"], [2.0, 4.0])
                self.assertEqual(record["pass_wall_tok_s"], [50.0, 25.0])


if __name__ == "__main__":
    unittest.main()
