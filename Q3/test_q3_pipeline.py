import tempfile,unittest,json
from pathlib import Path
import q3_pipeline as q
class Tests(unittest.TestCase):
 def test_only_and_include_are_disjoint_and_exhaust_membership(self):
  names=list('ABCDEFG')
  rows=[{'paper_id':'1','disciplines':'["A"]'},{'paper_id':'2','disciplines':'["A","B"]'},{'paper_id':'3','disciplines':'["A","B","C"]'}]
  g=q.groups(rows,names)
  self.assertEqual([r['paper_id'] for r in g['ABES_ONLY']],['1'])
  self.assertEqual([r['paper_id'] for r in g['ABES_INCLUDE']],['2','3'])
  self.assertEqual(len(g['AH_ONLY']),0);self.assertEqual(len(g['AH_INCLUDE']),2)
 def test_frozen_input_change_is_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'inputs').mkdir()
   rows=[dict(paper_id='1',disciplines='["A"]',breadth=1)]
   q.save(p/'inputs/q2_publications.csv',rows)
   (p/'anchors_v2.json').write_text('{}')
   q.dump(p/'q3_config.json',dict(main_names=list('ABCDEFG'),input_sha256=q.digest(p/'inputs/q2_publications.csv'),anchors_sha256=q.digest(p/'anchors_v2.json')))
   self.assertEqual(len(q.context(p)[1]),1)
   (p/'inputs/q2_publications.csv').write_bytes((p/'inputs/q2_publications.csv').read_bytes()+b'\n')
   with self.assertRaises(ValueError):q.context(p)
if __name__=='__main__':unittest.main()
