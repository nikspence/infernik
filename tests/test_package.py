import unittest


class PackageSmokeTest(unittest.TestCase):
    def test_import(self):
        import infernik

        self.assertEqual(infernik.__name__, "infernik")
