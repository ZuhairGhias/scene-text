import hashlib, importlib.util, json, subprocess, sys, tempfile, unittest, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class PackagerTests(unittest.TestCase):
    def test_manifest_identifies_model_and_preserves_provenance(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);(d/'model.vmfb').write_bytes(b'fixture-model');(d/'compile.json').write_text('{"flags":["generic"]}')
            cmd=[sys.executable,str(ROOT/'tools/package_model.py'),str(d/'model.vmfb'),'--abi','arm64-v8a','--name','Test','--compilation-json',str(d/'compile.json'),'--output',str(d/'bundle.zip')]
            subprocess.run(cmd,check=True,capture_output=True)
            with zipfile.ZipFile(d/'bundle.zip') as z:
                self.assertEqual(set(z.namelist()),{'manifest.json','model.vmfb'})
                m=json.loads(z.read('manifest.json'))
                self.assertEqual(m['model_sha256'],hashlib.sha256(b'fixture-model').hexdigest())
                self.assertEqual(m['compilation_settings'],{'flags':['generic']})
                self.assertEqual(m['input_shape'],[1,3,192,320])
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
    def test_empty_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);(d/'m').write_bytes(b'm');(d/'c').write_text('{}')
            r=subprocess.run([sys.executable,str(ROOT/'tools/package_model.py'),str(d/'m'),'--abi','x86_64','--name','Test','--compilation-json',str(d/'c'),'--output',str(d/'b.zip')],capture_output=True)
            self.assertNotEqual(r.returncode,0);self.assertFalse((d/'b.zip').exists())
if __name__=='__main__':unittest.main()
