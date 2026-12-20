import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import database
class DatabaseTests(unittest.TestCase):
    def test_save_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(database, 'DB', Path(tmp)/'test.sqlite3'):
                database.init_db()
                database.save_prediction({'ExperienceYears': 3}, 'TestModel', 'Spełnia wymagania', .7)
                self.assertEqual(len(database.history()), 1)
                self.assertEqual(database.history()[0]['probability'], .7)
                database.init_db()
                self.assertEqual(len(database.history()), 1)
    def test_invalid_probability(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(database, 'DB', Path(tmp)/'test.sqlite3'):
                database.init_db()
                with self.assertRaises(Exception):
                    database.save_prediction({},'X','Y',1.5)
if __name__=='__main__': unittest.main()
