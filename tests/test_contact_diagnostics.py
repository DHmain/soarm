import unittest
from types import SimpleNamespace
from soarm.sim_to_real.validate_adapted_scene import contact_diagnostic_callback


class ContactDiagnosticTests(unittest.TestCase):
    def test_original_guard_rejection_propagates_before_logging(self):
        summary = {}
        def reject(task, phase):
            raise RuntimeError('existing guard rejected')
        callback = contact_diagnostic_callback(reject, summary)
        with self.assertRaisesRegex(RuntimeError, 'existing guard rejected'):
            callback(None, 'descend')
        self.assertEqual(summary, {})

    def test_original_guard_called_on_each_logged_step(self):
        calls=[];summary={}
        task=SimpleNamespace(model=SimpleNamespace(geom=lambda name:SimpleNamespace(id=99)),
                             data=SimpleNamespace(contact=[]))
        callback=contact_diagnostic_callback(lambda t,p:calls.append(p),summary)
        callback(task,'lift');callback(task,'lift')
        self.assertEqual(calls,['lift','lift'])
        self.assertEqual(summary['lift']['steps'],2)
        self.assertEqual(summary['lift']['bilateral_cube_contact_steps'],0)
