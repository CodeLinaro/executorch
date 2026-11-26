"""On-device offline OpTrace/QHAS integration test for SmolVLA components."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from multiprocessing.connection import Listener
from pathlib import Path

from executorch.backends.qualcomm.export_utils import setup_common_args_and_variables


class TestSmolVLAOpTrace(unittest.TestCase):
    def test_debugger_generate_optrace(self) -> None:
        if not self.profile_pte_dir:
            self.skipTest("--profile-pte-dir is required")
        command = [
            "python",
            (
                f"{self.executorch_root}/examples/qualcomm/robotics/profile/smolvla/"
                "htp_profiling_on_device_op_trace_offline.py"
            ),
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--device",
            self.device,
            "--soc_model",
            self.soc_model,
            "--target",
            self.target,
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            "--profile_level",
            "3",
            "--pre_gen_pte",
            self.profile_pte_dir,
        ]
        if self.host:
            command.extend(("--host", self.host))

        process = subprocess.Popen(command, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            connection = listener.accept()
            process.communicate()
            self.assertEqual(process.returncode, 0)
            result = json.loads(connection.recv())

        if "Error" in result:
            self.fail(result["Error"])
        self.assertEqual(
            set(result["components"]),
            {"embedding_model", "prefix_model", "action_expert"},
        )
        for component_name, component in result["components"].items():
            with self.subTest(component=component_name):
                self.assertTrue(Path(component["pte_path"]).is_file())
                self.assertGreater(len(component["artifacts"]), 0)
                for artifact in component["artifacts"]:
                    with open(artifact["chrometrace_json"]) as file:
                        chrometrace = json.load(file)
                    for event in chrometrace["traceEvents"]:
                        self.assertIn("pid", event)
                    self.assertIsNotNone(artifact["qhas_json"])
                    with open(artifact["qhas_json"]) as file:
                        self.assertIn("data", json.load(file))
                    self.assertTrue(Path(artifact["qhas_html"]).is_file())


def setup_environment() -> list[str]:
    parser = setup_common_args_and_variables()
    parser.add_argument(
        "--profile-pte-dir",
        help="Directory produced by e2e.py --compile-profile-components.",
    )
    parser.add_argument("-r", "--executorch_root", required=True)
    parser.add_argument("-a", "--artifact_dir", required=True)
    args, unittest_args = parser.parse_known_args(namespace=unittest)
    TestSmolVLAOpTrace.host = args.host
    TestSmolVLAOpTrace.device = args.device
    TestSmolVLAOpTrace.soc_model = args.soc_model
    TestSmolVLAOpTrace.build_folder = args.build_folder
    TestSmolVLAOpTrace.executorch_root = args.executorch_root
    TestSmolVLAOpTrace.profile_pte_dir = args.profile_pte_dir
    TestSmolVLAOpTrace.artifact_dir = args.artifact_dir
    TestSmolVLAOpTrace.target = args.target
    TestSmolVLAOpTrace.ip = "localhost"
    TestSmolVLAOpTrace.port = 8080
    return sys.argv[:1] + unittest_args


if __name__ == "__main__":
    unittest.main(argv=setup_environment())
