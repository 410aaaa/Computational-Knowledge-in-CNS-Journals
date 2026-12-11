import argparse,csv,tempfile,unittest,json,contextlib,io
from pathlib import Path
import analyze_q2_origin as a
class AnalysisTests(unittest.TestCase):
 def test_growth_zero_baseline_and_nine_intervals(self):
  g=a.grow([1]*9+[2]);self.assertEqual(g['growth_2016_2025_pct'],100)
  self.assertAlmostEqual(g['CAGR_pct'],(2**(1/9)-1)*100,places=7)
  self.assertIsNone(a.grow([0]*9+[2])['CAGR_pct'])
  self.assertEqual(a.grow([0]*9+[2])['growth_status'],'new_from_zero')
 def test_only_include_combinations_and_fractional_accounting(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);anchors=Path(__file__).with_name('anchors_v2.json')
   schema=json.loads(anchors.read_text(encoding='utf-8-sig'))
   names=[n for n,x in schema['categories'].items() if x['kind']=='edition']
   L=names[4];E=names[3];P=names[5];rows=[]
   for year in range(2016,2026):
    labels=[E,L] if year==2017 else [E,L,P] if year==2018 else [L]
    rows.append({'paper_id':str(year),'Publication Year':year,'Article Title':'example','disciplines':json.dumps(labels),'breadth':len(labels),'mapping_status':'threshold_supported','needs_review':0})
   rows.append(dict(rows[-1],paper_id='extra',disciplines=json.dumps([E,L,P]),breadth=3))
   src=root/'input.csv';a.save(src,rows)
   out=root/'tables'
   with contextlib.redirect_stdout(io.StringIO()):a.analyze(argparse.Namespace(input=str(src),out=str(out),anchors=str(anchors)))
   fields={r['code']:r for r in a.read(out/'05_discipline_summary_ONLY_INCLUDE.csv')}
   self.assertEqual(int(fields['LS']['TOTAL_count']),11)
   self.assertEqual(int(fields['LS']['ONLY_count']),8)
   self.assertEqual(int(fields['LS']['INCLUDE_count']),3)
   pair={r['pair']:r for r in a.read(out/'13_pair_cooccurrence_summary.csv')}
   self.assertEqual(int(pair['ECT+LS']['N']),3)
   self.assertEqual(int(pair['ECT+LS']['exact_double_N']),1)
   self.assertEqual(int(pair['ECT+LS']['in_triple_N']),2)
   meta=json.loads((out/'analysis_manifest.json').read_text(encoding='utf-8'))
   self.assertTrue(meta['all_accounting_checks_passed'])
   self.assertEqual(len(a.read(out/'02_annual_breadth_counts_shares_growth.csv')),10)
   self.assertEqual(fields['AH']['TOTAL_CAGR_pct'],'')
   with self.assertRaises(ValueError):a.analyze(argparse.Namespace(input=str(src),out=str(out),anchors=str(anchors)))
if __name__=='__main__':unittest.main()
