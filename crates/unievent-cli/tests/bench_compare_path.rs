//! PATH discovery follows verified Python console scripts, using the existing reader API worker.
use std::process::Command;

fn check(body: &str) {
    let helper = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bench_compare.py");
    let script = format!("import runpy,sys\nh=runpy.run_path(sys.argv[1])\n{body}");
    let python = if cfg!(windows) { "python" } else { "python3" };
    let out = Command::new(python).args(["-B", "-c", &script]).arg(helper).arg(env!("CARGO_BIN_EXE_event-vision-sdk")).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn compare_path_missing_console_stays_missing() {
    check("import importlib\nfrom unittest.mock import patch\na=next(a for a in h['ADAPTERS'] if a['id']=='faery')\nwith patch('shutil.which',return_value=None):\n assert h['path_python'](a) is None\nassert not next(a for a in h['ADAPTERS'] if a['id']=='evlib').get('console_script')\n");
}

#[test]
fn compare_path_shebang_supports_env_and_quoted_interpreters() {
    check("import tempfile,shlex\nfrom pathlib import Path\nfrom unittest.mock import patch\na=next(a for a in h['ADAPTERS'] if a['id']=='faery')\nwith tempfile.TemporaryDirectory() as d:\n executable=Path(d)/'faery'\n for header in ['#!/usr/bin/env python3', '#!'+shlex.quote(sys.executable), '#!/usr/bin/env -S '+shlex.quote(sys.executable)]:\n  executable.write_text(header+'\\nraise RuntimeError(\"never invoke the console CLI\")\\n')\n  with patch('shutil.which',side_effect=lambda name:str(executable) if name=='faery' else sys.executable):\n   result=h['path_python'](a)\n  assert result['status']=='path python' and result['python_command']==[sys.executable],result\n  assert result['path_executable']==str(executable),result\n");
}

#[test]
fn compare_path_non_python_executable_is_unavailable() {
    check("import tempfile\nfrom pathlib import Path\nfrom unittest.mock import patch\nwith tempfile.TemporaryDirectory() as d:\n for name in ['eventcv','aestream']:\n  a=next(a for a in h['ADAPTERS'] if a['id']==name)\n  executable=Path(d)/name\n  for payload in [b'\\x7fELFbinary',b'#!/bin/sh\\nexit 0\\n']:\n   executable.write_bytes(payload)\n   with patch('shutil.which',return_value=str(executable)):\n    result=h['path_python'](a)\n   assert result['status']=='unavailable' and result['path_executable']==str(executable) and 'standalone CLI benchmark unavailable' in result['detail'],result\n");
}

#[test]
fn compare_path_rejects_unusable_interpreters_and_extra_commands() {
    check("import tempfile,shlex\nfrom pathlib import Path\nfrom unittest.mock import patch\na=next(a for a in h['ADAPTERS'] if a['id']=='faery')\nwith tempfile.TemporaryDirectory() as d:\n executable=Path(d)/'faery'\n missing=Path(d)/'absent'/'python3'\n for header in ['#!'+shlex.quote(str(missing)), '#!/usr/bin/env python3', '#!'+shlex.quote(sys.executable)+' -c pass']:\n  executable.write_text(header+'\\n')\n  with patch('shutil.which',side_effect=lambda name:str(executable) if name=='faery' else None):\n   result=h['path_python'](a)\n  assert result['status']=='unavailable' and result.get('detail'),result\n");
}

#[test]
fn compare_path_keeps_selected_python_when_module_imports() {
    check("import importlib\nfrom unittest.mock import patch\na=next(a for a in h['ADAPTERS'] if a['id']=='faery')\nwith patch.object(importlib,'import_module',return_value=object()):\n assert h['probe'](a,'raw')['module_importable'] is True\ndef child(command,result):\n if command[0]=='native-cli': return {'status':'ok','events':1,'seconds':1.0,'peak_rss_bytes':None}\n return {'status':'not installed','module_importable':True,'detail':'optional dependency missing'}\ndef forbidden(*args): raise AssertionError('selected Python already imports the module')\nwith patch.dict(h['run'].__globals__, {'child':child,'file_kind':lambda p:'raw','digest_file':lambda *a:{'digest':'a'*64},'path_python':forbidden}):\n report=h['run'](['native-cli'],'unused.raw',1)\nassert all(r['status']=='not installed' for r in report['readers'][1:]),report\n");
}

#[cfg(unix)]
#[test]
fn compare_path_console_bridge_reads_fixture_through_real_workers() {
    check("import json,os,shlex,subprocess,tempfile\nfrom pathlib import Path\nwith tempfile.TemporaryDirectory() as d:\n root=Path(d); bindir=root/'bin'; bindir.mkdir(); modules=root/'modules'; modules.mkdir(); coordinator=root/'coordinator'; coordinator.mkdir(); bridges=root/'Python bridge'; bridges.mkdir()\n fixture=root/'input.raw'; fixture.write_bytes(b'% evt 3.0\\n% format EVT3;width=4;height=4\\n% end\\n\\x00\\x80\\x00\\x00\\x00\\x28')\n (coordinator/'sitecustomize.py').write_text('import sys\\nclass CoordinatorMissing:\\n def find_spec(self,fullname,path=None,target=None):\\n  if fullname.split(\".\")[0]==\"faery\": raise ModuleNotFoundError(\"coordinator has no faery\")\\nsys.meta_path.insert(0,CoordinatorMissing())\\n')\n (modules/'faery.py').write_text('import numpy as np\\nclass Events:\\n def to_array(self): return np.array([(0,0,True,0)],dtype=[(\"x\",\"u2\"),(\"y\",\"u2\"),(\"on\",\"?\"),(\"t\",\"i8\")])\\ndef events_stream_from_file(path): return Events()\\n')\n interpreter=bridges/'python3'\n interpreter.write_text('#!'+sys.executable+'\\nimport sys,runpy\\nsys.meta_path=[f for f in sys.meta_path if type(f).__name__!=\"CoordinatorMissing\"]\\nsys.path.insert(0,'+repr(str(modules))+')\\nsys.argv=sys.argv[1:]\\nif sys.argv[0]==\"-B\": sys.argv=sys.argv[1:]\\nrunpy.run_path(sys.argv[0],run_name=\"__main__\")\\n'); interpreter.chmod(0o755)\n console=bindir/'faery'; console.write_text('#!'+shlex.quote(str(interpreter))+'\\nraise RuntimeError(\"do not guess a console invocation\")\\n'); console.chmod(0o755)\n env=dict(os.environ,PATH=str(bindir),PYTHONPATH=str(coordinator),PYTHONDONTWRITEBYTECODE='1')\n command=[sys.argv[2],'bench','--compare',str(fixture),'--reps','1','--json','--python',sys.executable]\n output=subprocess.run(command,env=env,capture_output=True,text=True)\n assert output.returncode==0,output.stderr\n row=next(r for r in json.loads(output.stdout)['readers'] if r['reader']=='faery')\n assert row['status']=='ok' and row['events']==1 and row['same_output']=='same',row\n assert row['path_executable']==str(console) and row['python_command']==[str(interpreter)],row\n");
}
