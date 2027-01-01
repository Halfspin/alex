import asyncio
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from openai import AsyncOpenAI

with patch("boto3.client"):
    import lambda_handler as planner


class ClientLifecycleTests(unittest.TestCase):
    def test_client_is_closed_after_each_invocation(self):
        clients = []
        loops = []

        def create_client():
            loops.append(asyncio.get_running_loop())
            client = AsyncOpenAI(api_key="test-key")
            clients.append(client)
            return client

        context = SimpleNamespace(failures={})
        with (
            patch.object(planner, "AsyncOpenAI", side_effect=create_client),
            patch.object(planner, "db", MagicMock()),
            patch.object(planner, "handle_missing_instruments"),
            patch.object(planner, "update_instrument_prices"),
            patch.object(planner, "load_portfolio_summary", return_value={}),
            patch.object(planner, "create_agent", return_value=("test-model", [], "task", context)),
            patch.object(planner, "trace", return_value=nullcontext()),
            patch.object(planner.Runner, "run", new=AsyncMock()),
        ):
            asyncio.run(planner.run_orchestrator("job-1"))
            asyncio.run(planner.run_orchestrator("job-2"))

        self.assertEqual(len(clients), 2)
        self.assertIsNot(loops[0], loops[1])
        self.assertTrue(all(client.is_closed() for client in clients))


if __name__ == "__main__":
    unittest.main()
