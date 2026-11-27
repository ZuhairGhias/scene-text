import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import build

class NativeBuildTests(unittest.TestCase):
    def test_missing_record_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);(d/'libbenchmark.so').write_bytes(b'old runtime')
            with self.assertRaises(ValueError):build.validate_native_build(d,'arm64-v8a')
    def test_revision_abi_and_library_hash_are_checked(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);lib=d/'libbenchmark.so';lib.write_bytes(b'new runtime')
            build.record_native_build(d,'arm64-v8a')
            build.validate_native_build(d,'arm64-v8a')
            with self.assertRaises(ValueError):build.validate_native_build(d,'x86_64')
            lib.write_bytes(b'old runtime')
            with self.assertRaises(ValueError):build.validate_native_build(d,'arm64-v8a')
            lib.write_bytes(b'new runtime');record=json.loads((d/'runtime-build.json').read_text());record['runtime_revision']='old';(d/'runtime-build.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):build.validate_native_build(d,'arm64-v8a')

    def test_smoke_assets_and_java_pin_must_match(self):
        from unittest.mock import patch
        import shutil
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            shutil.copytree(ROOT/'assets/smoke',root/'assets/smoke')
            java=root/'src/org/cs521/benchmark/Fixtures.java';java.parent.mkdir(parents=True);java.write_text((ROOT/'src/org/cs521/benchmark/Fixtures.java').read_text())
            with patch.object(build,'ROOT',root):
                build.validate_runtime_assets()
                original=java.read_text();java.write_text(original.replace(build.REV,'old'))
                with self.assertRaises(ValueError):build.validate_runtime_assets()
                java.write_text(original)
                (root/'assets/smoke/arm64-v8a/add.vmfb').write_bytes(b'stale bytecode')
                with self.assertRaises(ValueError):build.validate_runtime_assets()
