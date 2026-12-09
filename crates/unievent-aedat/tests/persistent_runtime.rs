//! Linux affinity and post-fork reader checks run in an isolated child with a bounded deadline.
#[cfg(target_os = "linux")]
mod fault_support;
#[cfg(target_os = "linux")]
mod linux {
    use std::process::{Command, Stdio};
    use std::os::unix::process::CommandExt;
    use super::fault_support;

    fn read() {
        let bytes = fault_support::file(&(0..32).map(|i| (0, vec![i * 3, i * 3 + 1, i * 3 + 2])).collect::<Vec<_>>(), false);
        assert_eq!(fault_support::decode(&bytes, 1, 0).0, fault_support::decode(&bytes, 0, 0).0);
    }
    fn mask() -> libc::cpu_set_t {
        let mut mask = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut mask) }, 0);
        mask
    }
    fn set(mask: &libc::cpu_set_t) {
        assert_eq!(unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), mask) }, 0);
    }
    fn body() {
        let original = mask();
        let cpus: Vec<_> = (0..libc::CPU_SETSIZE as usize).filter(|&i| unsafe { libc::CPU_ISSET(i, &original) }).take(2).collect();
        if cpus.len() == 2 {
            let mut pools = Vec::new();
            for &cpu in &cpus {
                let mut singleton = unsafe { std::mem::zeroed() };
                unsafe { libc::CPU_ZERO(&mut singleton); libc::CPU_SET(cpu, &mut singleton); }
                set(&singleton);
                read();
                let pool = unievent_parallel::pool_for(2).unwrap();
                pool.broadcast(|_| {
                    let worker_mask = mask();
                    for i in 0..libc::CPU_SETSIZE as usize {
                        assert_eq!(unsafe { libc::CPU_ISSET(i, &worker_mask) }, i == cpu);
                    }
                });
                pools.push(pool);
            }
            assert!(!std::sync::Arc::ptr_eq(&pools[0], &pools[1]), "equal-cardinality affinity changes need new workers");
        } else {
            eprintln!("SKIP_TWO_MASK_AFFINITY: one admitted CPU; real reader and fork checks still run");
        }
        set(&original);
        read();
        // Parent keeps a live cache and worker registry. The child must never touch inherited synchronization.
        for reopen in [true, false] {
            let pid = unsafe { libc::fork() };
            assert!(pid >= 0);
            if pid == 0 {
                if reopen { read(); }
                // Process-long cache states have no destructor, including a child that never uses the factory.
                std::process::exit(0);
            }
            let mut status = 0;
            assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
            assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0);
        }
        read();
        eprintln!("READER_FORK_CHECKS_COMPLETE: reopen and no-factory child exit");
    }
    #[test]
    fn runtime_child() { if std::env::var_os("EVENT_VISION_SDK_AEDAT_RUNTIME_CHILD").is_some() { body(); } }

    #[test]
    fn today_aedat_persistent_runtime() {
        let mut child = Command::new(std::env::current_exe().unwrap()).args(["--exact", "linux::runtime_child", "--nocapture"])
            .env("EVENT_VISION_SDK_AEDAT_RUNTIME_CHILD", "1").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).process_group(0).spawn().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(25);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() { break status; }
            if std::time::Instant::now() >= deadline { unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL); } break child.wait().unwrap(); }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let output = child.wait_with_output().unwrap();
        {
            for line in String::from_utf8_lossy(&output.stdout).lines().chain(String::from_utf8_lossy(&output.stderr).lines()) { eprintln!("child: {line}"); }
        }
        assert!(status.success(), "AEDAT_PERSISTENT_RUNTIME: affinity or fork child failed or timed out");
    }
}
