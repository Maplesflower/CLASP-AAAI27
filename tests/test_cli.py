import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

class CliTests(unittest.TestCase):
    def run_score(self, path):
        return subprocess.run([sys.executable,'-m','scripts.score_predictions',str(path)],capture_output=True,text=True)

    def test_score_cli_success(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'predictions.jsonl'
            p.write_text(json.dumps(dict(id='a',answer='yes',prediction='Yes'))+'\n')
            result=self.run_score(p)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout)['closed_accuracy_pct'],100)

    def test_score_cli_refuses_incomplete_run(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'predictions.jsonl'
            p.write_text(json.dumps(dict(id='a',answer='yes',prediction='Yes'))+'\n')
            Path(str(p)+'.metadata.json').write_text(json.dumps(dict(complete=False,n=2)))
            result=self.run_score(p)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Incomplete run',result.stderr)

    def test_score_cli_refuses_failed_sample(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'predictions.jsonl'
            p.write_text(json.dumps(dict(id='a',error='inference failed'))+'\n')
            result=self.run_score(p)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('inference failed',result.stderr)

    def test_inference_help_without_model_dependencies(self):
        result=subprocess.run([sys.executable,'-m','scripts.evaluate','--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--keep-ratio',result.stdout)

    def test_non_clasp_method_rejected(self):
        result=subprocess.run([sys.executable,'-m','scripts.evaluate',
                               '--manifest','unused.jsonl','--output','unused-output.jsonl',
                               '--model','unused-model','--method','full'],
                              capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('invalid choice',result.stderr)
