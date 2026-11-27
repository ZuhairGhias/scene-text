import hashlib, importlib.util, json, subprocess, sys, tempfile, unittest, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class PackagerTests(unittest.TestCase):
    def test_manifest_identifies_model_and_preserves_provenance(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);(d/'model.vmfb').write_bytes(b'fixture-model');(d/'compile.json').write_text(json.dumps({'flags':['generic'],'compiler_revision':'89ece87b89852100c0a4ac3d515e14842d090967'}))
            cmd=[sys.executable,str(ROOT/'tools/package_model.py'),str(d/'model.vmfb'),'--abi','arm64-v8a','--name','Test','--compilation-json',str(d/'compile.json'),'--output',str(d/'bundle.zip')]
            subprocess.run(cmd,check=True,capture_output=True)
            with zipfile.ZipFile(d/'bundle.zip') as z:
                self.assertEqual(set(z.namelist()),{'manifest.json','model.vmfb'})
                m=json.loads(z.read('manifest.json'))
                self.assertEqual(m['model_sha256'],hashlib.sha256(b'fixture-model').hexdigest())
                self.assertEqual(m['compilation_settings'],{'flags':['generic'],'compiler_revision':'89ece87b89852100c0a4ac3d515e14842d090967'})
                self.assertEqual(m['input_shape'],[1,3,192,320])
                self.assertEqual(m['runtime_revision'],m['compilation_settings']['compiler_revision'])
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
    def test_empty_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);(d/'m').write_bytes(b'm');(d/'c').write_text('{}')
            r=subprocess.run([sys.executable,str(ROOT/'tools/package_model.py'),str(d/'m'),'--abi','x86_64','--name','Test','--compilation-json',str(d/'c'),'--output',str(d/'b.zip')],capture_output=True)
            self.assertNotEqual(r.returncode,0);self.assertFalse((d/'b.zip').exists())

class RevisionTests(unittest.TestCase):
    EXPECTED = '89ece87b89852100c0a4ac3d515e14842d090967'
    def test_bad_revision_rejected_before_output_directory(self):
        records = [{'flags':['generic']}, {'compiler_revision':None}, {'compiler_revision':13},
                   {'compiler_revision':''}, {'compiler_revision':'3.13.0'},
                   {'compiler_revision':'e4a3b0405d7d23554da26403658d0e8c3c5ecf25'},
                   ['not an object']]
        for record in records:
            with self.subTest(record=record), tempfile.TemporaryDirectory() as t:
                d=Path(t);(d/'m').write_bytes(b'm');(d/'c').write_text(json.dumps(record))
                r=subprocess.run([sys.executable,str(ROOT/'tools/package_model.py'),str(d/'m'),'--abi','arm64-v8a','--name','Test','--compilation-json',str(d/'c'),'--output',str(d/'new'/'b.zip')],capture_output=True,text=True)
                self.assertNotEqual(r.returncode,0)
                self.assertIn(self.EXPECTED,r.stderr)
                self.assertFalse((d/'new').exists())
    def test_invalid_record_does_not_change_existing_zip(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);(d/'m').write_bytes(b'm');(d/'c').write_text('{"compiler_revision":"wrong"}');(d/'b.zip').write_bytes(b'keep')
            r=subprocess.run([sys.executable,str(ROOT/'tools/package_model.py'),str(d/'m'),'--abi','arm64-v8a','--name','Test','--compilation-json',str(d/'c'),'--output',str(d/'b.zip')],capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0);self.assertIn(self.EXPECTED,r.stderr);self.assertEqual((d/'b.zip').read_bytes(),b'keep')

if __name__=='__main__':unittest.main()
