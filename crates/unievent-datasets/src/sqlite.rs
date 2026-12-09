//! ROS2 sqlite3 storage. Read-only C API, no SQL extension loading or execution of file content.
use crate::{Builder,Options,Result};
use crate::ros::Topic;
use std::ffi::{CString,CStr,c_char,c_void};
use std::path::Path;
use std::collections::BTreeMap;

#[cfg(windows)]
fn beside_python()->Vec<std::ffi::OsString> {
    let Some(dir)=std::env::current_exe().ok().and_then(|e|e.parent().map(Path::to_path_buf)) else{return Vec::new()};
    let mut dirs=vec![dir.join("DLLs"),dir.clone()];
    if let Ok(cfg)=std::fs::read_to_string(dir.join("..").join("pyvenv.cfg")) {
        if let Some(home)=cfg.lines().find_map(|l|l.strip_prefix("home").and_then(|r|r.trim_start().strip_prefix('=')).map(|v|v.trim().to_string())) {
            dirs.push(Path::new(&home).join("DLLs"));
            dirs.push(Path::new(&home).to_path_buf());
        }
    }
    dirs.into_iter().map(|d|d.join("sqlite3.dll")).filter(|p|p.is_file()).map(Into::into).collect()
}

#[cfg(not(windows))]
fn beside_python()->Vec<std::ffi::OsString> {Vec::new()}

pub(crate) fn read(path:&Path,o:&Options,b:&mut Builder)->Result<()> {
    let names:Vec<_>=if let Some(p)=std::env::var_os("EVENT_VISION_SDK_SQLITE_LIBRARY"){vec![p]}else{let mut v:Vec<std::ffi::OsString>=vec!["libsqlite3.so.0".into(),"libsqlite3.dylib".into(),"sqlite3.dll".into()];v.extend(beside_python());v};
    let lib=names.iter().find_map(|n|unsafe{crate::load_library(n)}.ok()).ok_or_else(||format!("ROS2 db3 needs sqlite3; set EVENT_VISION_SDK_SQLITE_LIBRARY ({}) (tried {names:?})",crate::LIBRARY_PATH_TRUST))?;
    // sqlite3's stable C ABI. Handles never escape this call; all connections are read-only.
    unsafe {
        // Builds with SQLITE_OMIT_AUTOINIT, such as the sqlite3.dll CPython ships on Windows, fault without this call.
        let initialize=lib.get::<unsafe extern "C" fn()->i32>(b"sqlite3_initialize\0").map_err(|e|e.to_string())?;
        if initialize()!=0 {return Err("sqlite3 initialization failed".into());}
        let open=lib.get::<unsafe extern "C" fn(*const c_char,*mut *mut c_void,i32,*const c_char)->i32>(b"sqlite3_open_v2\0").map_err(|e|e.to_string())?;
        let close=lib.get::<unsafe extern "C" fn(*mut c_void)->i32>(b"sqlite3_close\0").map_err(|e|e.to_string())?;
        let p=CString::new(path.to_string_lossy().as_bytes()).map_err(|_|"NUL in db3 path")?;let mut db=std::ptr::null_mut();
        if open(p.as_ptr(),&mut db,1,std::ptr::null())!=0 {if !db.is_null(){close(db);}return Err("sqlite3 read-only open failed".into());}
        let result=(||->Result<()> {
            let prepare=lib.get::<unsafe extern "C" fn(*mut c_void,*const c_char,i32,*mut *mut c_void,*mut *const c_char)->i32>(b"sqlite3_prepare_v2\0").map_err(|e|e.to_string())?;
            let step=lib.get::<unsafe extern "C" fn(*mut c_void)->i32>(b"sqlite3_step\0").map_err(|e|e.to_string())?;
            let finish=lib.get::<unsafe extern "C" fn(*mut c_void)->i32>(b"sqlite3_finalize\0").map_err(|e|e.to_string())?;
            let integer=lib.get::<unsafe extern "C" fn(*mut c_void,i32)->i64>(b"sqlite3_column_int64\0").map_err(|e|e.to_string())?;
            let text=lib.get::<unsafe extern "C" fn(*mut c_void,i32)->*const c_char>(b"sqlite3_column_text\0").map_err(|e|e.to_string())?;
            let blob=lib.get::<unsafe extern "C" fn(*mut c_void,i32)->*const u8>(b"sqlite3_column_blob\0").map_err(|e|e.to_string())?;
            let length=lib.get::<unsafe extern "C" fn(*mut c_void,i32)->i32>(b"sqlite3_column_bytes\0").map_err(|e|e.to_string())?;
            let query=|sql:&[u8], row:&mut dyn FnMut(*mut c_void)->Result<()>|->Result<()> {
                let mut stmt=std::ptr::null_mut();if prepare(db,sql.as_ptr().cast(),-1,&mut stmt,std::ptr::null_mut())!=0{return Err("unknown ROS2 db3 schema; expected topics(id,name,type,serialization_format) and messages(id,topic_id,data)".into());}
                let result=(||{loop{match step(stmt){100=>row(stmt)?,101=>return Ok(()),_=>return Err("sqlite3 query failed/corrupt database".into())}}})();finish(stmt);result
            };
            let get_text=|s,col|->Result<String>{let p=text(s,col);if p.is_null(){Err("NULL ROS2 topic metadata".into())}else{Ok(CStr::from_ptr(p).to_string_lossy().into_owned())}};
            let mut topics=BTreeMap::new();
            query(b"SELECT id,name,type,serialization_format FROM topics ORDER BY id\0",&mut |s|{
                let id=u32::try_from(integer(s,0)).map_err(|_|"invalid ROS2 topic id")?;
                topics.insert(id,Topic{name:get_text(s,1)?,ty:get_text(s,2)?,encoding:get_text(s,3)?});Ok(())
            })?;
            let mut messages=Vec::new();
            query(b"SELECT topic_id,data FROM messages ORDER BY id\0",&mut |s|{
                let id=u32::try_from(integer(s,0)).map_err(|_|"invalid ROS2 message topic id")?;let n=length(s,1);let ptr=blob(s,1);
                if n<0 || (n>0 && ptr.is_null()){return Err("invalid ROS2 message blob".into());}
                messages.push((id,if n==0{Vec::new()}else{crate::ros::payload(&topics,id,std::slice::from_raw_parts(ptr,n as usize))}));Ok(())
            })?;
            b.format="ROS2/db3".into();crate::ros::deliver(messages,topics,o,b)
        })();close(db);result
    }
}
