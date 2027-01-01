import os
import subprocess
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import test_simple


class RunnerEnvironmentTests(unittest.TestCase):
    def test_agent_uses_its_own_environment(self):
        completed = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with redirect_stdout(StringIO()), patch.dict(os.environ, {"VIRTUAL_ENV": "backend/.venv"}):
            with patch.object(test_simple.subprocess, "run", return_value=completed) as run:
                self.assertTrue(test_simple.test_agent("reporter"))

        child_env = run.call_args.kwargs["env"]
        self.assertNotIn("VIRTUAL_ENV", child_env)
        self.assertEqual(child_env["MOCK_LAMBDAS"], "true")
        self.assertEqual(child_env["PYTHONIOENCODING"], "utf-8")
        self.assertEqual(run.call_args.kwargs["cwd"], str(test_simple.Path(test_simple.__file__).parent / "reporter"))


if __name__ == "__main__":
    unittest.main()
