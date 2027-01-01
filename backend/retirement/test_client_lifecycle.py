import asyncio
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from openai import AsyncOpenAI

import lambda_handler as retirement


class ClientLifecycleTests(unittest.TestCase):
    def test_client_is_closed_after_each_invocation(self):
        clients = []
        loops = []
        db = MagicMock()

        def create_client():
            loops.append(asyncio.get_running_loop())
            client = AsyncOpenAI(api_key="test-key")
            clients.append(client)
            return client

        run = AsyncMock(return_value=SimpleNamespace(final_output="Test analysis"))
        with (
            patch.object(retirement, "AsyncOpenAI", side_effect=create_client),
            patch.object(retirement, "Database", return_value=db),
            patch.object(retirement, "get_user_preferences", return_value={}),
            patch.object(retirement, "create_agent", return_value=("test-model", [], "test task")),
            patch.object(retirement, "get_holdings_without_price", return_value=[]),
            patch.object(retirement, "trace", return_value=nullcontext()),
            patch.object(retirement.Runner, "run", run),
        ):
            asyncio.run(retirement.run_retirement_agent("job-1", {}))
            asyncio.run(retirement.run_retirement_agent("job-2", {}))

        self.assertEqual(len(clients), 2)
        self.assertIsNot(clients[0], clients[1])
        self.assertIsNot(loops[0], loops[1])
        self.assertTrue(all(client.is_closed() for client in clients))
        self.assertEqual(run.await_count, 2)


if __name__ == "__main__":
    unittest.main()
