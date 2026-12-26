import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from examples import deepseek


class BackendContract(unittest.TestCase):
    @patch.dict("os.environ", {"DEEPSEEK_MODEL": "local-test"})
    def test_generation_uses_injected_client(self):
        client = Mock()
        create = client.chat.completions.create
        msg = SimpleNamespace(content='{"answers": ["example"]}')
        choice = SimpleNamespace(message=msg, finish_reason="stop")
        create.return_value = SimpleNamespace(
            choices=[choice], usage=SimpleNamespace(total_tokens=17)
        )
        with patch.object(deepseek, "_client", return_value=client):
            reply = deepseek.generate([])
            self.assertEqual(reply.answers, ("example",))
            self.assertEqual(reply.tokens, 17)
            self.assertEqual(create.call_args.kwargs["extra_body"]["thinking"]["type"], "disabled")
            choice.finish_reason = "length"
            with self.assertRaises(RuntimeError):
                deepseek.generate([])
