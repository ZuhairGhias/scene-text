import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]

class FixtureTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('pack', ROOT/'tools/package_fixtures.py')
        self.pack = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.pack)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name, values in [('a', [1,2,3,4]), ('b', [10,20,30,40]), ('r', [11,22,33,44])]:
            (self.root/name).write_bytes(struct.pack('<4f', *values))
        case = dict(id='case-v1', name='Case', contract='addition-v1', inputs=['a','b'], reference='r',
                    provenance=dict(source='synthetic', reference_model='addition', preprocessing='none'))
        self.definition = dict(pack_id='pack-v1', name='Pack', fixtures=[case])
    def run_pack(self):
        p=self.root/'definition.json'; p.write_text(json.dumps(self.definition))
        self.pack.package(p, self.root/'out.zip')
    def test_multiple_cases(self):
        self.definition['fixtures'].append(dict(self.definition['fixtures'][0], id='case-v2'))
        self.run_pack()
        with zipfile.ZipFile(self.root/'out.zip') as z:
            m=json.loads(z.read('manifest.json'))
            self.assertEqual(len(m['fixtures']),2)
            self.assertEqual(m['fixtures'][0]['input_shape'],[4])
            self.assertEqual(len(z.namelist()),7)
            self.assertEqual(len(m['fixtures'][0]['input_sha256'][0]),64)
    def test_bad_cases_leave_no_zip(self):
        original=json.loads(json.dumps(self.definition))
        for change in ['duplicate','unknown','provenance','size','nan','id']:
            with self.subTest(change=change):
                self.definition=json.loads(json.dumps(original))
                case=self.definition['fixtures'][0]
                (self.root/'a').write_bytes(struct.pack('<4f',1,2,3,4))
                if change=='duplicate':self.definition['fixtures'].append(case.copy())
                if change=='unknown':case['contract']='unknown'
                if change=='provenance':case['provenance']={}
                if change=='size':(self.root/'a').write_bytes(b'bad')
                if change=='nan':(self.root/'a').write_bytes(struct.pack('<4f',float('nan'),2,3,4))
                if change=='id':case['id']='../escape'
                with self.assertRaises((ValueError,KeyError)):self.run_pack()
                self.assertFalse((self.root/'out.zip').exists())
    def test_existing_output_preserved(self):
        (self.root/'out.zip').write_bytes(b'existing')
        with self.assertRaises(FileExistsError):self.run_pack()
        self.assertEqual((self.root/'out.zip').read_bytes(),b'existing')
