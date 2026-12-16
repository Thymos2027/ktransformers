import unittest
from analyze import intersection,duration

class TestOverlap(unittest.TestCase):
    def test_union(self):
        self.assertEqual(duration([(0,10),(6,12),(2,4),(14,16)]),14)
    def test_exposed(self):
        self.assertEqual(intersection([(1,6),(7,10)],[(2,8),(4,8)]),5)
        self.assertEqual(intersection([],[(3,4)]),0)
