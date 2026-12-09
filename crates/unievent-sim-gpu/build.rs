use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_esim_fast)");
    println!("cargo:rerun-if-changed=src/esim_fast.cu");
    println!("cargo:rerun-if-env-changed=OPENEVENT_CUDA_ARCH");
    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        if PathBuf::from("/usr/local/cuda/bin/nvcc").exists() {
            "/usr/local/cuda/bin/nvcc".to_string()
        } else {
            "nvcc".to_string()
        }
    });
    if Command::new(&nvcc).arg("--version").output().is_err() {
        return;
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out_dir.join("esim_fast.o");
    let lib = out_dir.join("libesim_fast.a");
    let arch = env::var("OPENEVENT_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC",
            &format!("-arch={arch}"),
            "-c",
            "src/esim_fast.cu",
            "-o",
            obj.to_str().unwrap(),
        ])
        .status()
        .expect("nvcc failed");
    assert!(status.success(), "nvcc compilation failed");
    let ar = Command::new("ar")
        .args(["rcs", lib.to_str().unwrap(), obj.to_str().unwrap()])
        .status()
        .expect("ar failed");
    assert!(ar.success(), "ar failed");
    println!("cargo:rustc-cfg=has_esim_fast");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=static=esim_fast");
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=rt");
    println!("cargo:rustc-link-lib=dylib=pthread");
}
