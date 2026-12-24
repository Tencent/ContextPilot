import unittest

from infer.src.contextpilot import StateManager


class MemoryDateTest(unittest.TestCase):
    def test_iso_timestamp_keeps_the_day_in_memory_links(self):
        manager = StateManager()

        def terms(timestamp):
            return manager._time_terms({"episodes": [{"timestamp": timestamp}]})

        morning = terms("2025-04-03T08:00:00Z")
        self.assertEqual(morning & terms("2025-04-03T13:00:00Z"), {"2025-04-03"})
        self.assertFalse(morning & terms("2025-04-04T08:00:00Z"))
        self.assertEqual(morning & terms("2025-04-03"), {"2025-04-03"})
