const PR_SET_VMA: libc::c_int = 0x5356_4d41;
const PR_SET_VMA_ANON_NAME: libc::c_ulong = 0;

/// Whether this kernel names anonymous memory; the error names the reason it cannot.
pub fn anon_names() -> Result<(), String> {
    let page = match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
        n if n > 0 => n as usize,
        _ => 4096,
    };
    let at = unsafe { libc::mmap(std::ptr::null_mut(), page, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    assert_ne!(at, libc::MAP_FAILED, "ANON_NAME_PROBE_MAP {}", std::io::Error::last_os_error());
    let name = c"event-vision-sdk-anon-name-probe";
    let set = unsafe { libc::prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, at as libc::c_ulong, page as libc::c_ulong, name.as_ptr() as libc::c_ulong) };
    let err = std::io::Error::last_os_error();
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    unsafe { libc::munmap(at, page) };
    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    let release = release.trim();
    if set != 0 {
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL), "ANON_NAME_PROBE_PRCTL {err}");
        return Err(format!("kernel {release} cannot name anonymous memory: prctl(PR_SET_VMA_ANON_NAME) returned EINVAL"));
    }
    if !maps.contains("[anon:event-vision-sdk-anon-name-probe]") {
        return Err(format!("kernel {release} accepted PR_SET_VMA_ANON_NAME but shows no named region in /proc/self/maps"));
    }
    Ok(())
}
