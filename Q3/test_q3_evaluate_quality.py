import unittest,tempfile,json
from pathlib import Path
import q3_evaluate_quality as q
class Tests(unittest.TestCase):
 def test_set_overlap_and_undefined_diversity(self):
  self.assertAlmostEqual(q.jaccard(['alpha','beta'],['beta','gamma']),1/3)
  self.assertIsNone(q.diversity([]));self.assertIsNone(q.jaccard([],[]))
 def test_actual_cv_excludes_outlier_topic_but_retains_reference(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'inputs').mkdir();(root/'anchors_v2.json').write_text('{}')
   corpus=root/'inputs/q2_publications.csv'
   q.save(corpus,[dict(paper_id=str(i),text=s) for i,s in enumerate(['alpha beta alpha beta','gamma delta gamma delta','unique noise word'])])
   c=dict(input_sha256=q.sha(corpus),anchors_sha256=q.sha(root/'anchors_v2.json'),vectorizer=dict(stop_words='english',ngram_range=[1,1],min_df=1,max_df=1.0))
   q.dump(root/'q3_config.json',c);results=root/'results';p=results/'topics/ALL/seed_42';p.mkdir(parents=True)
   q.save(p/'documents.csv',[dict(paper_id='0',topic=0),dict(paper_id='1',topic=1),dict(paper_id='2',topic=-1)])
   q.save(p/'topic_keywords.csv',[dict(topic=t,rank=k+1,word=w) for t,words in enumerate([['alpha','beta'],['gamma','delta']]) for k,w in enumerate(words)])
   q.dump(p/'completed.json',dict(group='ALL',seed=42,documents_hash=q.sha(p/'documents.csv')))
   q.dump(results/'completed_pipeline.json',dict(input_hash=q.sha(corpus),run_count=1))
   out=root/'quality';q.evaluate(root,results,out,topn=2)
   r=q.read(out/'model_quality_by_seed.csv')[0]
   self.assertEqual(r['reference_N'],'3');self.assertEqual(r['topics'],'2');self.assertEqual(r['outlier_N'],'1')
   self.assertEqual(float(r['topic_diversity']),1);self.assertEqual(float(r['jaccard_pair_mean']),0)
   self.assertTrue(r['c_v_mean']);self.assertEqual(len(q.read(out/'topic_coherence.csv')),2)
   with self.assertRaises(FileExistsError):q.evaluate(root,results,out,topn=2)
if __name__=='__main__':unittest.main()
