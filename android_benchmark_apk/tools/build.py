#!/usr/bin/env python3
"""Offline APK builder using installed SDK/NDK/JDK and a pinned IREE source checkout."""
import argparse, os, pathlib, shutil, subprocess, zipfile, json, hashlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
from package_model import EXPECTED_COMPILER_REVISION
REV=EXPECTED_COMPILER_REVISION

def record_native_build(directory, abi):
    record=dict(runtime_revision=REV, target_abi=abi,
                library_sha256=hashlib.sha256((directory/'libbenchmark.so').read_bytes()).hexdigest())
    (directory/'runtime-build.json').write_text(json.dumps(record,indent=2)+'\n')

def validate_native_build(directory, abi):
    try:
        record=json.loads((directory/'runtime-build.json').read_text())
        digest=hashlib.sha256((directory/'libbenchmark.so').read_bytes()).hexdigest()
        valid=(record.get('runtime_revision')==REV and record.get('target_abi')==abi
               and record.get('library_sha256')==digest)
    except (OSError,ValueError,AttributeError):
        valid=False
    if not valid:
        raise ValueError(f'Unverified or stale native library for {abi}; expected IREE {REV}. Run a full native build without --skip-native.')

def validate_runtime_assets():
    source=(ROOT/'src/org/cs521/benchmark/Fixtures.java').read_text()
    if f'REVISION="{REV}"' not in source:
        raise ValueError('Fixtures.java runtime revision differs from the compiler pin')
    for abi in ('arm64-v8a','x86_64'):
        directory=ROOT/'assets/smoke'/abi
        manifest=json.loads((directory/'manifest.json').read_text())
        if (manifest.get('runtime_revision')!=REV
            or manifest.get('compilation_settings',{}).get('compiler_revision')!=REV
            or manifest.get('model_sha256')!=hashlib.sha256((directory/'add.vmfb').read_bytes()).hexdigest()):
            raise ValueError(f'Regenerate {abi} smoke assets with IREE {REV}')
def run(args,**kw):
    print('+',' '.join(map(str,args)),flush=True);subprocess.run(list(map(str,args)),check=True,**kw)
def main():
    p=argparse.ArgumentParser();p.add_argument('--abis',default='arm64-v8a,x86_64');p.add_argument('--skip-native',action='store_true');p.add_argument('--tests',action='store_true');a=p.parse_args()
    validate_runtime_assets()
    abis=a.abis.split(',')
    if not abis or any(x not in ('arm64-v8a','x86_64') for x in abis):p.error('unsupported ABI')
    sdk=pathlib.Path(os.environ.get('ANDROID_SDK_ROOT',str(pathlib.Path.home()/'Library/Android/sdk')))
    java=pathlib.Path(os.environ['JAVA_HOME'])/'bin'
    bt=sdk/'build-tools/33.0.1';android=sdk/'platforms/android-33/android.jar'
    build=ROOT/'build';build.mkdir(exist_ok=True);out=ROOT/'dist';out.mkdir(exist_ok=True)
    env=os.environ.copy();env['PATH']=str(java)+os.pathsep+env.get('PATH','')
    if not a.skip_native:
        src=pathlib.Path(os.environ['IREE_SOURCE_DIR']).resolve();ndk=pathlib.Path(os.environ['ANDROID_NDK']).resolve();host=pathlib.Path(os.environ['IREE_HOST_BIN_DIR']).resolve()
        actual=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
        if actual!=REV:raise SystemExit('IREE revision mismatch: '+actual)
        for abi in abis:
            run(['cmake','-S',ROOT/'native','-B',build/f'native-{abi}','-G','Ninja',f'-DIREE_SOURCE_DIR={src}',f'-DIREE_HOST_BIN_DIR={host}',f'-DCMAKE_TOOLCHAIN_FILE={ndk}/build/cmake/android.toolchain.cmake',f'-DANDROID_ABI={abi}','-DANDROID_PLATFORM=android-29','-DCMAKE_BUILD_TYPE=Release','-DANDROID_STL=c++_static'],env=env)
            run(['cmake','--build',build/f'native-{abi}','--target','cs521_benchmark','--parallel',os.environ.get('BUILD_JOBS','2')],env=env)
            record_native_build(build/f'native-{abi}',abi)
    for abi in abis:
        validate_native_build(build/f'native-{abi}',abi)
    classes=build/'classes';dex=build/'dex'
    for d in [classes,dex]:
        if d.exists():shutil.rmtree(d)
        d.mkdir()
    source=list((ROOT/'src').rglob('*.java'))
    if a.tests:source+=list((ROOT/'tests/android').rglob('*.java'))
    run([java/'javac','--release','8','-classpath',android,'-d',classes,*source],env=env)
    jar=build/'classes.jar';run([java/'jar','cf',jar,'-C',classes,'.'],env=env)
    run([bt/'d8','--lib',android,'--min-api','29','--output',dex,jar],env=env)
    manifest=(ROOT/'AndroidManifest.xml').read_text()
    if a.tests:manifest=manifest.replace('<application ', '<application android:debuggable="true" ').replace('</manifest>','<instrumentation android:name="org.cs521.benchmark.AppTests" android:targetPackage="org.cs521.benchmark" android:label="Benchmark integration tests" /></manifest>')
    mf=build/'AndroidManifest.xml';mf.write_text(manifest)
    unsigned=build/'unsigned.apk';aligned=build/'aligned.apk'
    run([bt/'aapt','package','-f','-M',mf,'-I',android,'-A',ROOT/'assets','-F',unsigned],env=env)
    with zipfile.ZipFile(unsigned,'a',zipfile.ZIP_DEFLATED) as z:
        z.write(dex/'classes.dex','classes.dex')
        for abi in abis:
            lib=build/f'native-{abi}/libbenchmark.so'
            # Strip a distribution copy; preserve native debug symbols in build/.
            stripped=build/f'libbenchmark-{abi}.so';shutil.copy2(lib,stripped)
            ndk=os.environ.get('ANDROID_NDK')
            if ndk:
                strips=list(pathlib.Path(ndk).glob('toolchains/llvm/prebuilt/*/bin/llvm-strip'))
                if strips:run([strips[0],'--strip-unneeded',stripped])
            z.write(stripped,f'lib/{abi}/libbenchmark.so')
    run([bt/'zipalign','-f','4',unsigned,aligned],env=env)
    key=build/'development.keystore'
    if not key.exists():run([java/'keytool','-genkeypair','-keystore',key,'-storepass','android','-keypass','android','-alias','development','-keyalg','RSA','-keysize','2048','-validity','3650','-dname','CN=CS521 Development'],env=env)
    apk=out/('android_benchmark_apk-tests.apk' if a.tests else 'android_benchmark_apk.apk')
    run([bt/'apksigner','sign','--ks',key,'--ks-pass','pass:android','--key-pass','pass:android','--out',apk,aligned],env=env)
    run([bt/'apksigner','verify','--verbose',apk],env=env)
    (out/(apk.name+'.sha256')).write_text(hashlib.sha256(apk.read_bytes()).hexdigest()+'  '+apk.name+'\n')
    print(f'APK: {apk} ({apk.stat().st_size/1048576:.2f} MiB)')
if __name__=='__main__':main()
