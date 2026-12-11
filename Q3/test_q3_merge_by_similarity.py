import unittest
import numpy as np
from q3_merge_by_similarity import partition

class MergeTests(unittest.TestCase):
 def test_prevents_similarity_chain(self):
  sim=np.array([[1,.8,.5],[.8,1,.8],[.5,.8,1]])
  labels=partition(sim,.75)
  self.assertEqual(len(set(labels)),2)
  self.assertNotEqual(labels[0],labels[2])
 def test_single(self):
  self.assertEqual(partition(np.array([[1.]]),.75).tolist(),[0])
 def test_threshold_controls_resolution(self):
  sim=np.array([[1,.8,.7],[.8,1,.7],[.7,.7,1]])
  self.assertEqual(len(set(partition(sim,.65))),1)
  self.assertEqual(len(set(partition(sim,.75))),2)
  self.assertEqual(len(set(partition(sim,.85))),3)

if __name__=='__main__':unittest.main()
