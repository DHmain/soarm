import json
import unittest
from unittest.mock import patch, MagicMock
from soarm.language.command import interpret, validate_plan, execute


class LanguageCommandTests(unittest.TestCase):
    def test_supported_tasks(self):
        for action, destination in [('pick_place', 'basket'), ('grasp', 'none')]:
            self.assertEqual(validate_plan(dict(action=action, object='red_cube',
                             destination=destination, reason='test'))['action'], action)

    def test_invalid_plans_never_dispatch(self):
        valid = dict(action='pick_place', object='red_cube', destination='basket', reason='test')
        for changes in [dict(action='reject'), dict(action='shell'), dict(object='green_cube'),
                        dict(destination='none'), dict(joints=[0]*6), dict(reason=3)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                execute(dict(valid, **changes), None, None)

    def test_structured_llm_protocol(self):
        plan = dict(action='pick_place', object='red_cube', destination='basket', reason='test')
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {'message': {'content': json.dumps(plan)}}).encode()
        with patch('soarm.language.command.urlopen', return_value=response) as call:
            self.assertEqual(interpret('빨간 큐브를 바구니에 옮겨', 'test', 'http://localhost:11434'), plan)
            payload = json.loads(call.call_args.args[0].data)
            self.assertFalse(payload['stream'])
            self.assertEqual(payload['format']['type'], 'object')

    def test_malformed_llm_output(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"message":{"content":"not json"}}'
        with patch('soarm.language.command.urlopen', return_value=response), self.assertRaises(ValueError):
            interpret('test', 'test', 'http://localhost:11434')


if __name__ == '__main__':
    unittest.main()
