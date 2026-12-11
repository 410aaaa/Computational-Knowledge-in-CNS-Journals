import tempfile,unittest,importlib.util,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('fresh_run',Path(__file__).with_name('run_project.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(unittest.TestCase):
 def test_prepare_does_not_read_test_labels_and_protects_inputs(self):
  old=m.ROOT
  try:
   with tempfile.TemporaryDirectory() as tmp:
    m.ROOT=Path(tmp)
    for d in ['Q1/results','Q2/inputs']:(m.ROOT/d).mkdir(parents=True)
    m.save(m.ROOT/'Q1/results/selected_publications_final.csv',[{'paper_id':x,'text':'example','disciplines':'[]'} for x in 'abcd'])
    m.save(m.ROOT/'Q2/inputs/development_labels.csv',[{'paper_id':x,'gold_disciplines':'["Life Sciences"]'} for x in 'ab'])
    m.dump(m.ROOT/'Q2/inputs/split_definition.json',dict(development_ids=list('ab'),test_ids=['c'],excluded_prior_ids=['a','c']))
    (m.ROOT/'Q2/inputs/test_reference_labels.csv').write_text('TEST LABELS MUST NOT BE READ')
    m.dump(m.ROOT/'Q2/anchors_v2.json',{});m.dump(m.ROOT/'Q2/encoding_config.json',{})
    m.q2_prepare();s=m.load(m.ROOT/'Q2/work/dataset/split.json')
    self.assertEqual(s['development_ids'],list('ab'));self.assertEqual(s['test_ids'],[])
    self.assertEqual(s['excluded_prior_ids'],['c'])
    m.q2_prepare()
    m.dump(m.ROOT/'Q2/encoding_config.json',{'changed':True})
    with self.assertRaises(ValueError):m.q2_prepare()
  finally:m.ROOT=old
 def test_sources_compile_without_generating_bytecode_or_results(self):
  for p in Path(__file__).parent.rglob('*.py'):compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
if __name__=='__main__':unittest.main()
