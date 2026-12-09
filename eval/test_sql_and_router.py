import os
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from helpdesk.sql import is_safe_readonly_sql, validate_and_run_sql


class TestSQLSafetyAndExecution(unittest.TestCase):
    def test_allows_select_and_cte(self):
        self.assertTrue(is_safe_readonly_sql("SELECT * FROM trains LIMIT 5;"))
        self.assertTrue(is_safe_readonly_sql("WITH t AS (SELECT number FROM trains) SELECT * FROM t;"))

    def test_blocks_mutations_and_injection(self):
        unsafe_queries = [
            "DROP TABLE trains;",
            "DELETE FROM stations WHERE code = 'NDLS';",
            "INSERT INTO trains VALUES ('99999', 'Fake');",
            "UPDATE trains SET name = 'X';",
            "PRAGMA table_info(trains);",
            "ATTACH DATABASE ':memory:' AS mem;",
            "SELECT * FROM trains; DROP TABLE trains;",
            "",
        ]
        for q in unsafe_queries:
            self.assertFalse(is_safe_readonly_sql(q), f"Expected unsafe query to be blocked: {q}")

    def test_readonly_sqlite_execution(self):
        rows = validate_and_run_sql("SELECT number, name FROM trains WHERE number = '12951';")
        self.assertIsInstance(rows, list)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["number"], "12951")


if __name__ == "__main__":
    unittest.main(verbosity=2)
