use crate::{Builder,Options,Result};

pub(crate) fn read(bytes:&[u8], format:&str, _o:&Options, b:&mut Builder)->Result<()> {
    if bytes.len() % 5 != 0 { return Err("truncated ATIS 40-bit record".into()); }
    match format {
        "nmnist" => b.geometry((34,34),"N-MNIST convention")?,
        "ncaltech101" => b.geometry((240,180),"N-Caltech101 convention")?,
        // N-CARS distributions vary (ATIS, DAT, preprocessed lists); only explicit ATIS bytes here.
        _ => b.require_geometry()?,
    }
    b.format="ATIS40".into();
    let mut wrap=0i64;
    for e in bytes.chunks_exact(5) {
        // Orchard's format reserves y=240 as an explicit 2^13-us overflow marker.
        // A bare decrease has no such witness and is recorded as a time regression, never guessed as a wrap.
        if e[1] == 240 {
            wrap=wrap.checked_add(1<<13).ok_or("ATIS timestamp overflow")?;
            b.controls+=1;
            continue;
        }
        let t=(((e[2] as i64 & 0x7f)<<16) | ((e[3] as i64)<<8) | e[4] as i64)
            .checked_add(wrap).ok_or("ATIS timestamp overflow")?;
        b.event(e[0] as i64,e[1] as i64,(e[2]>>7) as i64,t)?;
    }
    Ok(())
}
