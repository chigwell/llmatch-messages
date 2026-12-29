import io
import re
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage

from llmatch_messages import llmatch


class RetryTests(unittest.TestCase):
    def run_scenario(self, limit, responses, success):
        llm = Mock()
        llm.invoke.side_effect = responses
        output = io.StringIO()
        with patch("llmatch_messages.time.sleep") as sleep, redirect_stdout(output):
            result = llmatch(
                [HumanMessage(content="Reply with OK")],
                llm=llm,
                pattern="OK",
                max_retries=limit,
                verbose=True,
            )

        self.assertEqual(result["success"], success)
        self.assertEqual(llm.invoke.call_count, len(responses))
        self.assertEqual(sleep.call_count, len(responses) - 1)
        self.assertEqual(result["retries_attempted"], len(responses) - 1)
        self.assertEqual(
            re.findall(r"Attempt (\d+/\d+)", output.getvalue()),
            [f"{i}/{limit + 1}" for i in range(1, len(responses) + 1)],
        )

    def test_zero_retries_still_invokes_once(self):
        self.run_scenario(0, [AIMessage(content="no match")], False)

    def test_exhausted_budget(self):
        for failure in (AIMessage(content="no match"), None, RuntimeError("busy")):
            with self.subTest(failure=failure):
                self.run_scenario(3, [failure] * 4, False)

    def test_success_on_last_retry(self):
        self.run_scenario(1, [None, AIMessage(content="OK")], True)

    def test_first_success_leaves_retries_unused(self):
        self.run_scenario(3, [AIMessage(content="OK")], True)
