use crate::{Builder,Options,Result};
use parquet::column::reader::ColumnReader;
use parquet::file::reader::{FileReader,SerializedFileReader};
use std::fs::File;
use std::path::Path;

const BATCH:usize=1<<16;
const NAMES:[(&str,&[&str]);4]=[("x",&["x"]),("y",&["y"]),("p",&["p","polarity"]),("t",&["t","ts","timestamp"])];

fn perr(e:impl std::fmt::Display)->String { format!("Parquet: {e}") }

fn drain<T:Copy+Default>(mut read:impl FnMut(&mut Vec<T>,&mut Vec<i16>,&mut Vec<i16>)->Result<usize>,mut to:impl FnMut(T)->i64)->Result<Vec<i64>> {
    let (mut out,mut values,mut def,mut rep)=(Vec::new(),Vec::new(),Vec::new(),Vec::new());
    loop {
        values.clear(); def.clear(); rep.clear();
        if read(&mut values,&mut def,&mut rep)?==0 { return Ok(out); }
        out.extend(values.iter().map(|&v|to(v)));
    }
}

fn column(r:ColumnReader)->Result<Vec<i64>> {
    match r {
        ColumnReader::Int32ColumnReader(mut c)=>drain(|v,d,e|c.read_records(BATCH,Some(d),Some(e),v).map(|n|n.0).map_err(perr),|v:i32|v as i64),
        ColumnReader::Int64ColumnReader(mut c)=>drain(|v,d,e|c.read_records(BATCH,Some(d),Some(e),v).map(|n|n.0).map_err(perr),|v:i64|v),
        ColumnReader::BoolColumnReader(mut c)=>drain(|v,d,e|c.read_records(BATCH,Some(d),Some(e),v).map(|n|n.0).map_err(perr),|v:bool|v as i64),
        _=>Err("Parquet event columns must be integer or boolean".into()),
    }
}

pub(crate) fn read(path:&Path, _o:&Options, b:&mut Builder)->Result<()> {
    b.require_geometry()?;
    b.format="Parquet".into();
    let reader=SerializedFileReader::new(File::open(path).map_err(|e|e.to_string())?).map_err(perr)?;
    let meta=reader.metadata();
    let schema=meta.file_metadata().schema_descr();
    let mut at=[usize::MAX;4];
    for i in 0..schema.num_columns() {
        let path=schema.column(i);
        let parts=path.path().parts();
        let top=parts[0].to_ascii_lowercase();
        for (k,(_,names)) in NAMES.iter().enumerate() {
            if names.contains(&top.as_str()) {
                if at[k]!=usize::MAX { return Err(format!("Parquet has two columns for {:?}",NAMES[k].0)); }
                at[k]=i;
            }
        }
    }
    if let Some(k)=at.iter().position(|&i|i==usize::MAX) {
        return Err(format!("Parquet has no event column {:?}; events need x, y, t and p columns, flat or lists per row",NAMES[k].0));
    }
    let mut rows=0i64;
    for g in 0..reader.num_row_groups() {
        let group=reader.get_row_group(g).map_err(perr)?;
        rows+=group.metadata().num_rows();
        let x=column(group.get_column_reader(at[0]).map_err(perr)?)?;
        let y=column(group.get_column_reader(at[1]).map_err(perr)?)?;
        let p=column(group.get_column_reader(at[2]).map_err(perr)?)?;
        let t=column(group.get_column_reader(at[3]).map_err(perr)?)?;
        if x.len()!=y.len() || x.len()!=p.len() || x.len()!=t.len() {
            return Err(format!("Parquet row group {g}: columns hold {} x, {} y, {} p and {} t values",x.len(),y.len(),p.len(),t.len()));
        }
        b.room(x.len() as u64)?;
        for i in 0..x.len() { b.event(x[i],y[i],p[i],t[i])?; }
    }
    b.header.push(("parquet.rows".into(),rows.to_string()));
    Ok(())
}
