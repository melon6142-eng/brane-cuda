use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

fn build_hip_hsaco(manifest: &str, out_dir: &str) {
    let rocm_core = env::var("ROCM_CORE").unwrap_or_else(|_| {
        "/home/evo/.venvs/inkling-halo/lib/python3.12/site-packages/_rocm_sdk_core".to_string()
    });
    let arch = env::var("QWEN4_HIP_ARCH").unwrap_or_else(|_| "gfx1151".to_string());
    let clang = format!("{rocm_core}/lib/llvm/bin/clang++");
    let bitcode = format!("{rocm_core}/lib/llvm/amdgcn/bitcode");
    let src = Path::new(manifest).join("hip").join("qwen4_core_gfx1151.hip");
    let hsaco = Path::new(out_dir).join("qwen4_core_gfx1151.hsaco");

    let status = Command::new(&clang)
        .args([
            "-x", "hip", "--cuda-device-only", "-O3",
            &format!("--offload-arch={arch}"),
            "-mno-wavefrontsize64",
            &format!("--rocm-path={rocm_core}"),
            &format!("--rocm-device-lib-path={bitcode}"),
            "-nogpuinc",
        ])
        .arg(&src)
        .arg("-o")
        .arg(&hsaco)
        .status()
        .expect("failed to run AMD clang++ for .hsaco build");
    assert!(status.success(), "AMD clang++ .hsaco compile failed");

    println!("cargo:rustc-cfg=feature=\"hip\"");
    println!("cargo:rerun-if-changed=hip/qwen4_core_gfx1151.hip");
    println!("cargo:rerun-if-env-changed=ROCM_CORE");
    println!("cargo:rerun-if-env-changed=QWEN4_HIP_ARCH");
}

fn nvcc(manifest: &str, arch: &str, src: &str, obj: &Path) {
    let status = Command::new("/usr/local/cuda/bin/nvcc")
        .args([
            "-O3",
            "-gencode",
            &format!("arch=compute_{},code={}", arch.strip_prefix("sm_").unwrap_or(arch), arch),
            "-std=c++17",
            "-default-stream",
            "per-thread",
            "-Xcompiler",
            "-fPIC",
            "-c",
            "-I",
        ])
        .arg(Path::new(manifest).join("cuda").join("vendor"))
        .arg("-I")
        .arg("/home/tt/src/ref/TensorFold/zig/kernels/cuda")
        .arg(Path::new(manifest).join(src))
        .arg("-o")
        .arg(obj)
        .status()
        .expect("failed to run nvcc; ensure nvcc is on PATH");
    assert!(status.success(), "nvcc compile failed for {src}");
}

fn main() {
    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap();
    let out_dir = env::var("OUT_DIR").unwrap();

    let use_hip = env::var("QWEN4_BACKEND").map(|v| v == "hip").unwrap_or(false)
        || !Path::new("/usr/local/cuda/bin/nvcc").exists();

    if use_hip {
        build_hip_hsaco(&manifest, &out_dir);
        return;
    }

    let out = Path::new(&out_dir).join("cuda");
    fs::create_dir_all(&out).unwrap();

    let arch = env::var("QWEN4_ARCH").unwrap_or_else(|_| "sm_121a".to_string());
    let sources = [
        "cuda/kernels.cu",
        "cuda/vendor/fused_hc_m8.cu",
        "cuda/vendor/fused_gdn_core_m8.cu",
        "cuda/vendor/fused_moe_nvfp4_m8.cu",
        "cuda/vendor/dense_gemm_m8.cu",
        "cuda/vendor/qsa_indexer.cu",
        "cuda/vendor/qsa_sparse_attn.cu",
        "cuda/vendor/rollback_cuda.cu",
        "cuda/vendor/mtp.cu",
        "cuda/vendor/dflash2.cu",
        "cuda/vendor/a4_qmm.cu",
        "cuda/vendor/dflash2_a4.cu",
        "cuda/vendor/gemm_v4.cu",
        "cuda/vendor/fused_moe_v4.cu",
        "cuda/vendor/fused_hc_v4.cu",
        "cuda/vendor/fused_gdn_v4.cu",
        "cuda/vendor/tfk_live.cu",
        "cuda/loop.cu",
    ];
    let mut objs = Vec::new();
    for (i, src) in sources.iter().enumerate() {
        let obj = out.join(format!("part{i}.o"));
        nvcc(&manifest, &arch, src, &obj);
        objs.push(obj);
    }

    let lib = out.join("libqwen4_cuda.a");
    if lib.exists() {
        fs::remove_file(&lib).unwrap();
    }
    let stale = out.join("kernels.o");
    if stale.exists() {
        fs::remove_file(&stale).unwrap();
    }
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&lib);
    for obj in &objs {
        ar.arg(obj);
    }
    let status = ar.status().expect("failed to run ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-lib=static=qwen4_cuda");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    for src in sources {
        println!("cargo:rerun-if-changed={src}");
    }
    println!("cargo:rerun-if-changed=cuda/engine.cu");
    println!("cargo:rerun-if-changed=cuda/step_batch.cu");
    println!("cargo:rerun-if-changed=cuda/m4_extra.cu");
    println!("cargo:rerun-if-changed=cuda/loop.cu");
    println!("cargo:rerun-if-changed=cuda/loop.h");
    println!("cargo:rerun-if-changed=cuda/vendor/qwen4_kernels.h");
    println!("cargo:rerun-if-changed=cuda/vendor/a4_qmm.h");
    println!("cargo:rerun-if-changed=cuda/vendor/a4_snip.h");
}
