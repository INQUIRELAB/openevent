//! Comparisons exercise the embedded helper and the installed CLI, using only temporary fixtures.
use std::process::Command;

fn python() -> String {
    if cfg!(windows) { "python" } else { "python3" }.into()
}

fn helper_check(body: &str) {
    let helper = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bench_compare.py");
    let script = format!("import runpy, sys\nh = runpy.run_path(sys.argv[1])\n{body}");
    let out = Command::new(python()).args(["-B", "-c", &script]).arg(helper).arg(env!("CARGO_BIN_EXE_event-vision-sdk")).output().unwrap();
    assert!(out.status.success(), "helper check failed: {}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn compare_adapter_table_has_all_documented_readers() {
    helper_check("a=h['ADAPTERS']\nassert {v['id'] for v in a} == {'metavision','eventcv','evlib','expelliarmus','aestream','tonic','evutils','faery','dv_processing'}\nassert all(v['module'] and v['pip'] and v['source'].startswith('https://') and v['call'] for v in a)\n");
}

#[test]
fn compare_missing_rival_is_reported_without_installing() {
    helper_check("import importlib, shutil\nfrom unittest.mock import patch\na=h['ADAPTERS'][1]\nwith patch.object(importlib, 'import_module', side_effect=ModuleNotFoundError('test absent')), patch.object(shutil, 'which', return_value=None):\n r=h['probe'](a, 'raw')\nassert r['status']=='not installed', r\nassert r['pip'].startswith('python -m pip install '), r\n");
}

#[test]
fn compare_digest_detects_equal_sums_and_reports_first_index() {
    helper_check("a=[(1,2,1,10),(3,4,0,20),(5,6,1,30)]\nb=[(1,2,1,10),(3,6,0,20),(5,4,1,30)]\nr=h['compare_records'](a,b)\nassert r['same_output']=='differs' and r['first_differing_event_index']==1, r\nassert r['digest'] != r['reference_digest'] and len(r['digest'])==64, r\n");
}

#[test]
fn compare_digest_accepts_reordered_multiset() {
    helper_check("a=[(1,2,1,10),(3,4,0,20),(1,2,1,10)]\nr=h['compare_records'](a,[a[1],a[0],a[2]])\nassert r['same_output']=='same' and not r['order_same'] and r['first_differing_event_index']==0, r\n");
}

#[test]
fn compare_digest_reports_missing_tail() {
    helper_check("a=[(1,2,1,10),(3,4,0,20)]\nr=h['compare_records'](a,a[:1])\nassert r['same_output']=='differs' and r['first_differing_event_index']==1, r\n");
}

#[test]
fn compare_installed_unsupported_is_separate_from_missing() {
    helper_check("import importlib, shutil\nfrom unittest.mock import patch\na=dict(h['ADAPTERS'][0], formats=('raw',))\nwith patch.object(importlib, 'import_module', return_value=object()):\n r=h['probe'](a, 'mcap')\nassert r['status']=='unsupported format', r\n");
}

#[test]
fn compare_cli_json_contains_native_whole_file_measurement() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("input.raw");
    // Import noise must never leak into --json; force an installation-independent missing-rival case.
    std::fs::write(dir.path().join("sitecustomize.py"), "import sys,shutil\nshutil.which=lambda *a,**k:None\nprint('library startup noise')\nclass Missing:\n def find_spec(self, fullname, path=None, target=None):\n  if fullname.split('.')[0] in ('metavision_core','eventcv','evlib','expelliarmus','aestream','tonic','evutils','faery','dv_processing','numpy'):\n   raise ModuleNotFoundError('test missing '+fullname)\nsys.meta_path.insert(0,Missing())\n").unwrap();
    std::fs::write(&file, b"% evt 3.0\n% format EVT3;width=4;height=4\n% end\n\x00\x80\x00\x00\x00\x28").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk"))
        .args(["bench", "--compare"]).arg(&file).args(["--reps", "1", "--json", "--python", &python()])
        .env("PYTHONPATH", dir.path()).env("PYTHONDONTWRITEBYTECODE", "1").output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["schema"], "event_vision_sdk.bench-compare.v1");
    let rows = report["readers"].as_array().unwrap();
    assert_eq!(rows.len(), 10);
    let native = &rows[0];
    assert_eq!(native["reader"], "event-vision-sdk");
    assert_eq!(native["events"], 1);
    assert_eq!(native["same_output"], "same");
    assert_eq!(native["measurement"], "whole file to EventBatch");
    assert!(native["warm_median_s"].as_f64().unwrap() > 0.0);
    assert!(native["digest"].as_str().unwrap().len() == 64);
    assert!(report["cold"].as_str().unwrap().contains("not measured"));
    assert_eq!(rows[1]["status"], "not installed");
    assert!(rows[1]["pip"].as_str().unwrap().contains("vendor build/OS packages"));
    assert!(rows[2..].iter().all(|row| row["status"] == "not installed" && row["pip"].as_str().unwrap().starts_with("python -m pip install ")));
}

#[test]
fn compare_evutils_tuple_counts_events_instead_of_metadata() {
    helper_check("from types import SimpleNamespace\na={'id':'evutils'}\nc=SimpleNamespace(x=[1,2,3])\nassert h['event_count'](a,(c,{'triggers':[]}))==3\nassert h['event_count'](a,c)==3\n");
}

#[test]
fn compare_cli_differs_reports_first_index_through_real_workers() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("input.raw");
    let geometry = unievent_core::Geometry::new(4, 4);
    let events = unievent_stream::EventSlice { x: &[1], y: &[2], t: &[10], p: &[1], geometry };
    unievent_raw::write_raw(&file, &unievent_raw::FormatSpec { format: unievent_evt::EvtFormat::Evt21, geometry: Some(geometry), word_order: Default::default() }, &events, &[]).unwrap();
    std::fs::write(dir.path().join("sitecustomize.py"), "import sys,shutil\nshutil.which=lambda *a,**k:None\nclass Missing:\n def find_spec(self, fullname, path=None, target=None):\n  if fullname.split('.')[0] in ('metavision_core','eventcv','evlib','expelliarmus','aestream','tonic','evutils','dv_processing'):\n   raise ModuleNotFoundError('test missing '+fullname)\nsys.meta_path.insert(0,Missing())\n").unwrap();
    std::fs::write(dir.path().join("faery.py"), "import numpy as np\nclass Events:\n def to_array(self):\n  print('reader stdout noise')\n  return np.array([(2,2,True,10)],dtype=[('x','u2'),('y','u2'),('on','?'),('t','i8')])\ndef events_stream_from_file(path): return Events()\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(["bench", "--compare"]).arg(file)
        .args(["--reps", "1", "--json", "--python", &python()])
        .env("PYTHONPATH", dir.path()).env("PYTHONDONTWRITEBYTECODE", "1").output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let faery = report["readers"].as_array().unwrap().iter().find(|v| v["reader"] == "faery").unwrap();
    assert_eq!(faery["status"], "ok", "{faery}");
    assert_eq!(faery["same_output"], "differs");
    assert_eq!(faery["first_differing_event_index"], 0);
    assert_ne!(faery["digest"], faery["reference_digest"]);
}

#[test]
fn compare_digest_file_agrees_with_stdlib_and_detects_reordering() {
    helper_check("import tempfile\nfrom pathlib import Path\nfrom unittest.mock import patch\na=[(1,2,1,10),(3,4,0,20),(1,2,1,10)]\nb=[a[1],a[0],a[2]]\nwith tempfile.TemporaryDirectory() as d:\n r=Path(d)/'ref.evcd'; f=Path(d)/'out.evcd'\n r.write_bytes(b''.join(h['RECORD'].pack(*e) for e in a))\n f.write_bytes(b''.join(h['RECORD'].pack(*e) for e in b))\n expected=h['compare_records'](a,b)\n actual=h['digest_file'](f,r)\n assert actual['digest']==expected['digest'] and actual['first_differing_event_index']==0 and not actual['order_same'], actual\n with patch('importlib.import_module',side_effect=ImportError('numpy absent')):\n  fallback=h['digest_file'](f,r)\n assert fallback['digest']==actual['digest'] and fallback['first_differing_event_index']==0 and not fallback['order_same'],fallback\n");
}

#[test]
fn compare_stdlib_digest_handles_chunk_boundary_and_missing_tail() {
    helper_check("import hashlib,tempfile\nfrom pathlib import Path\na=h['RECORD'].pack(1,2,1,10); b=h['RECORD'].pack(3,4,0,20)\nwith tempfile.TemporaryDirectory() as d:\n r=Path(d)/'ref.evcd'; f=Path(d)/'out.evcd'\n r.write_bytes(a*65536+b+a)\n f.write_bytes(a*65537+b)\n actual=h['digest_file_stdlib'](f,r)\n assert actual['digest']==hashlib.sha256(a*65537+b).hexdigest() and actual['first_differing_event_index']==65536,actual\n f.write_bytes(a*65536)\n actual=h['digest_file_stdlib'](f,r)\n assert actual['events']==65536 and actual['first_differing_event_index']==65536,actual\n");
}

#[test]
fn compare_stdlib_sort_bounds_open_files_across_merge_passes() {
    helper_check("import builtins,hashlib,tempfile\nfrom pathlib import Path\nfrom unittest.mock import patch\noriginal=builtins.open; active=[0]; peak=[0]\nclass Tracked:\n def __init__(self,*a,**k): self.file=original(*a,**k)\n def __enter__(self):\n  active[0]+=1; peak[0]=max(peak[0],active[0]); return self.file\n def __exit__(self,*a): active[0]-=1; self.file.close()\nrecords=[h['RECORD'].pack(x,2,1,10) for x in range(20,0,-1)]\nwith tempfile.TemporaryDirectory() as d:\n f=Path(d)/'input.evcd'; f.write_bytes(b''.join(records))\n with patch.dict(h['digest_file_stdlib'].__globals__, {'SORT_CHUNK_BYTES':32,'SORT_FAN_IN':2}), patch('builtins.open',Tracked):\n  result=h['digest_file_stdlib'](f)\n assert result['digest']==hashlib.sha256(b''.join(sorted(records))).hexdigest(),result\n assert peak[0]<=3 and active[0]==0,peak\n");
}

#[test]
fn compare_timing_excludes_prepare_warmup_and_verification() {
    helper_check("from unittest.mock import patch\ng=h['worker'].__globals__\nclock=[0]\nreads=[]\ndef load():\n reads.append(1)\n clock[0]+=2\n return [1,2,3]\ndef prep(*args):\n clock[0]+=100\n return load\nwith patch.dict(g, {'probe':lambda *a: {'status':'ok'}, 'prepare':prep,'peak_rss':lambda:123}), patch('time.perf_counter',side_effect=lambda:clock[0]):\n r=h['worker']({'reader':'faery','path':'unused','kind':'raw','mode':'time'})\nassert r['seconds']==2 and r['events']==3 and len(reads)==2 and r['peak_rss_bytes']==123, r\n");
}

#[test]
fn compare_canonical_rejects_coordinate_or_timestamp_narrowing() {
    helper_check("import numpy as np\nfor column,value in [(0,65536),(1,-1),(2,float('nan')),(2,0.5)]:\n data=np.array([[1.,2.,10.,1.]])\n data[0,column]=value\n try: h['canonical'](data,{'id':'eventcv'})\n except ValueError: pass\n else: raise AssertionError('invalid canonical column '+str(column))\n");
}

#[test]
fn compare_canonical_rejects_invalid_polarity() {
    helper_check("import numpy as np\ntry: h['canonical'](np.array([[1,2,10,2]]),{'id':'eventcv'})\nexcept ValueError: pass\nelse: raise AssertionError('invalid polarity was narrowed')\n");
}

#[test]
fn compare_cli_rejects_duplicate_flags_and_live_mix() {
    // A valid control prevents the old parser's blanket rejection from satisfying the guards.
    let control = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(["bench", "--compare", "missing.raw", "--json"]).output().unwrap();
    assert_ne!(control.status.code(), Some(2), "--compare must be recognized before validating its options");
    for args in [
        vec!["bench", "--compare", "a.raw", "--reps", "0"],
        vec!["bench", "--compare", "a.raw", "--json", "--json"],
        vec!["bench", "--compare", "a.raw", "--compare"],
        vec!["bench", "--compare", "a.raw", "--secs", "1"],
        vec!["bench", "--compare", "a.raw", "--python"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "invalid compare arguments {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
}
