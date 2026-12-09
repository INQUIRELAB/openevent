//! Read the SDK's MCAP profile, keeping one decoder per source/boot and its recovery evidence.

pub(crate) use unievent_open::archive::decode;

pub(crate) fn info(path: &str, stream: Option<&str>) -> super::R {
    let (mut count, mut on, mut first, mut last) = (0u64,0u64,None,None);
    let summary = decode(path, stream, unievent_evt::TimeBase::FirstTimeHigh, unievent_open::archive::MEMORY_BUDGET, &mut unievent_core::Each(|x,y,p,t| {
        count += 1; on += (p == 1) as u64;
        if first.is_none() { first = Some((t,x,y,p)); } last = Some((t,x,y,p));
    }))?;
    if let Some(u) = &summary.unsupported { eprintln!("warning: {path}: {u}; the rest of the archive was not read"); }
    println!("file={path} format=MCAP records={} closed={} complete={}", summary.records, summary.closed, summary.complete);
    for source in summary.sources { println!("source={source}"); }
    println!("events={count} on_events={on} first_txyp={first:?} last_txyp={last:?}");
    println!("ledger={}", summary.ledger.to_json());
    Ok(())
}
