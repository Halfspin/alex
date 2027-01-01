import asyncio
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from openai import AsyncOpenAI

import judge
import lambda_handler as reporter


class ClientLifecycleTests(unittest.TestCase):
    def test_writer_and_judge_close_clients_per_invocation(self):
        clients = []
        loops = []
        db = MagicMock()
        evaluation = judge.Evaluation(feedback="Test feedback", score=90)

        def create_client():
            loops.append(asyncio.get_running_loop())
            client = AsyncOpenAI(api_key="test-key")
            clients.append(client)
            return client

        judge_run = AsyncMock(
            return_value=SimpleNamespace(final_output_as=lambda _: evaluation)
        )
        with (
            patch.object(reporter, "AsyncOpenAI", side_effect=create_client),
            patch.object(reporter, "create_agent", return_value=("test-model", [], "task", None)),
            patch.object(reporter, "trace", return_value=nullcontext()),
            patch.object(reporter.Runner, "run", new=AsyncMock(
                side_effect=[SimpleNamespace(final_output="Test report"),
                             SimpleNamespace(final_output="Test report")]
            )),
        ):
            asyncio.run(reporter.run_reporter_agent("job-1", {}, {}, db))
            asyncio.run(reporter.run_reporter_agent("job-2", {}, {}, db))

        with (
            patch.object(judge, "AsyncOpenAI", side_effect=create_client),
            patch.object(judge.Runner, "run", judge_run),
        ):
            asyncio.run(judge.evaluate("instructions", "task", "report"))
            asyncio.run(judge.evaluate("instructions", "task", "report"))

        self.assertEqual(len(clients), 4)
        self.assertIsNot(loops[0], loops[1])
        self.assertIsNot(loops[2], loops[3])
        self.assertTrue(all(client.is_closed() for client in clients))
        self.assertEqual(judge_run.await_count, 2)


if __name__ == "__main__":
    unittest.main()
