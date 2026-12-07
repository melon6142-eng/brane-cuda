// Standalone Pure-Rust + .hsaco (gfx1151 Wave32) parity & bandwidth benchmark
// for Qwen4-35B-A3B core kernels on AMD Strix Halo.

#[path = "../hip/mod.rs"]
mod hip;

use hip::{GpuBuf, HipEvent, HipModule, HipStream};
use std::ffi::{c_int, c_void};

const HSACO: &[u8] = include_bytes!("../../hip/qwen4_gfx1151.hsaco");

struct Rng(u32);
impl Rng {
    fn new(seed: u32) -> Self { Self(seed.max(1)) }
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2f32.powi(exp as i32 - 7)
    }
}

fn e2m1_lut(nib: u8) -> f32 {
    const TAB: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = TAB[(nib & 7) as usize];
    if nib & 8 != 0 { -v } else { v }
}

fn main() {
    let n_dev = hip::device_count();
    let (free_b, total_b) = hip::mem_info();
    println!(
        "=== qwen4-rs Pure-Rust + .hsaco (gfx1151 Wave32) ===\nDevices: {} | Memory: {:.1} / {:.1} GiB free | HSACO: {} bytes",
        n_dev,
        free_b as f64 / (1u64 << 30) as f64,
        total_b as f64 / (1u64 << 30) as f64,
        HSACO.len()
    );

    let module = HipModule::from_hsaco(HSACO);
    let fn_evict = module.get_fn("evict_l2_u32");
    let fn_rms = module.get_fn("rmsnorm_f32");
    let fn_nvfp4 = module.get_fn("nvfp4_gemv_f32");
    let fn_nvfp4_top8 = module.get_fn("nvfp4_gemv_top8_f32");
    let fn_fp8 = module.get_fn("fp8_gemv_f32");
    let fn_bf16 = module.get_fn("bf16_gemv_f32");
    let stream = HipStream::new();

    // 1. RMSNorm parity + timing (H=2048)
    {
        let n = 2048usize;
        let eps = 1e-6f32;
        let mut rng = Rng::new(0xC0FFEE);
        let x: Vec<f32> = (0..n).map(|_| rng.f32() * 2.0 - 1.0).collect();
        let w: Vec<f32> = (0..n).map(|_| 0.5 + rng.f32()).collect();
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let r = (mean_sq + eps).sqrt().recip();
        let y_cpu: Vec<f32> = x.iter().zip(&w).map(|(xi, wi)| xi * r * wi).collect();

        let dx = GpuBuf::from_slice(&x);
        let dw = GpuBuf::from_slice(&w);
        let dy = GpuBuf::<f32>::alloc(n);
        let mut px = dx.as_ptr();
        let mut pw = dw.as_ptr();
        let mut py = dy.as_ptr();
        let mut pn = n as c_int;
        let mut peps = eps;
        let mut args: [*mut c_void; 5] = [
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut pw as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut pn as *mut c_int) as *mut c_void,
            (&mut peps as *mut f32) as *mut c_void,
        ];
        unsafe { fn_rms.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args); }
        stream.sync();
        let mut y_gpu = vec![0.0f32; n];
        dy.copy_to_host(&mut y_gpu);
        let max_err = y_cpu.iter().zip(&y_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        // Benchmark direct vs HIP Graph
        let ev0 = HipEvent::new();
        let ev1 = HipEvent::new();
        let iters = 1000;
        ev0.record(&stream);
        for _ in 0..iters {
            unsafe { fn_rms.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args); }
        }
        ev1.record(&stream);
        ev1.sync();
        let direct_us = ev0.elapsed_ms(&ev1) * 1000.0 / iters as f32;

        // Capture 40-layer RMSNorm chain in HIP Graph
        stream.begin_capture();
        for _ in 0..40 {
            unsafe { fn_rms.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args); }
        }
        let graph = stream.end_capture();
        graph.launch(&stream);
        stream.sync();
        let g_iters = 200;
        ev0.record(&stream);
        for _ in 0..g_iters { graph.launch(&stream); }
        ev1.record(&stream);
        ev1.sync();
        let graph_us = ev0.elapsed_ms(&ev1) * 1000.0 / (g_iters * 40) as f32;

        println!(
            "[RMSNorm H=2048] max_err={:.2e} | direct={:.2} us/launch | HIP-Graph={:.2} us/kernel",
            max_err, direct_us, graph_us
        );
    }

    // L2 eviction buffer (128 MiB)
    let evict_elems: u64 = (128 * 1024 * 1024) / 4;
    let d_evict = GpuBuf::<u32>::alloc(evict_elems as usize);
    let evict = || {
        let mut pb = d_evict.as_ptr();
        let mut pn = evict_elems;
        let mut args: [*mut c_void; 2] = [
            (&mut pb as *mut *mut c_void) as *mut c_void,
            (&mut pn as *mut u64) as *mut c_void,
        ];
        let gx = ((evict_elems + 255) / 256) as u32;
        unsafe { fn_evict.launch((gx, 1, 1), (256, 1, 1), 0, &stream, &mut args); }
    };

    // 2. NVFP4 GEMV Parity + Cold Bandwidth (exact Qwen4-35B-A3B MoE top-8 dimensions)
    for &(label, n, k, groups, iters) in &[
        ("MoE gate/up top8 (N=512, K=2048)", 512usize, 2048usize, 8usize, 60usize),
        ("MoE down    top8 (N=2048, K=512)", 2048usize, 512usize, 8usize, 60usize),
    ] {
        let mut rng = Rng::new(0xBEE1 ^ (k as u32) ^ ((n as u32) << 16));
        let p_slot = n * (k / 2);
        let s_slot = n * (k / 16);
        let total_p = p_slot * groups;
        let total_s = s_slot * groups;
        let packed: Vec<u8> = (0..total_p).map(|_| (rng.next() >> 8) as u8).collect();
        let scales: Vec<u8> = (0..total_s).map(|_| 0x20 + (rng.next() as u8 % 32)).collect();
        let x: Vec<f32> = (0..k).map(|_| rng.f32() * 2.0 - 1.0).collect();
        let ts = 1.234567f32;

        // CPU parity on expert 0
        let mut y_cpu = vec![0.0f32; n];
        for row in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k {
                let blk = j >> 4;
                let byte = packed[row * (k / 2) + (j >> 1)];
                let nib = if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                acc += x[j] * e2m1_lut(nib) * fp8_e4m3_to_f32(scales[row * (k / 16) + blk]);
            }
            y_cpu[row] = acc * ts;
        }

        let dp = GpuBuf::from_slice(&packed);
        let ds = GpuBuf::from_slice(&scales);
        let dx = GpuBuf::from_slice(&x);
        let dy = GpuBuf::<f32>::alloc(n * groups);

        let mut pp = dp.as_ptr();
        let mut ps = ds.as_ptr();
        let mut pts = ts;
        let mut px = dx.as_ptr();
        let mut py = dy.as_ptr();
        let mut pn = n as c_int;
        let mut pk = k as c_int;
        let mut args: [*mut c_void; 7] = [
            (&mut pp as *mut *mut c_void) as *mut c_void,
            (&mut ps as *mut *mut c_void) as *mut c_void,
            (&mut pts as *mut f32) as *mut c_void,
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut pn as *mut c_int) as *mut c_void,
            (&mut pk as *mut c_int) as *mut c_void,
        ];
        let gx = ((n + 3) / 4) as u32;
        unsafe { fn_nvfp4_top8.launch((gx, groups as u32, 1), (128, 1, 1), 0, &stream, &mut args); }
        stream.sync();

        let mut y_gpu = vec![0.0f32; n * groups];
        dy.copy_to_host(&mut y_gpu);
        let max_err = y_cpu.iter().zip(&y_gpu[..n]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        // Cold L2-evicted timing across `iters`
        let ev0 = HipEvent::new();
        let ev1 = HipEvent::new();
        let mut total_ms = 0.0f64;
        for _ in 0..iters {
            evict();
            ev0.record(&stream);
            unsafe { fn_nvfp4_top8.launch((gx, groups as u32, 1), (128, 1, 1), 0, &stream, &mut args); }
            ev1.record(&stream);
            ev1.sync();
            total_ms += ev0.elapsed_ms(&ev1) as f64;
        }
        let avg_us = (total_ms * 1000.0) / iters as f64;
        let bytes = (total_p + total_s + k * 4 + n * groups * 4) as f64;
        let gbps = bytes / (avg_us * 1e-6) / 1e9;
        println!(
            "[NVFP4 {}] max_err={:.2e} | cold={:.1} us | {:.1} GB/s ({:.2} MB)",
            label, max_err, avg_us, gbps, bytes / 1e6
        );
    }

    // 3. Dense FP8 & BF16 GEMV (exact Qwen4 GDN QKV N=8192, K=2048)
    {
        let n = 8192usize;
        let k = 2048usize;
        let iters = 40usize;
        let mut rng = Rng::new(0x123456);
        let w_fp8: Vec<u8> = (0..n * k).map(|_| 0x20 + (rng.next() as u8 % 32)).collect();
        let rscales: Vec<f32> = (0..n).map(|_| 0.5 + rng.f32()).collect();
        let x: Vec<f32> = (0..k).map(|_| rng.f32() * 2.0 - 1.0).collect();

        let dw = GpuBuf::from_slice(&w_fp8);
        let drs = GpuBuf::from_slice(&rscales);
        let dx = GpuBuf::from_slice(&x);
        let dy = GpuBuf::<f32>::alloc(n);
        let mut pw = dw.as_ptr();
        let mut px = dx.as_ptr();
        let mut prs = drs.as_ptr();
        let mut py = dy.as_ptr();
        let mut pn = n as c_int;
        let mut pk = k as c_int;
        let mut args: [*mut c_void; 6] = [
            (&mut pw as *mut *mut c_void) as *mut c_void,
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut prs as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut pn as *mut c_int) as *mut c_void,
            (&mut pk as *mut c_int) as *mut c_void,
        ];
        let gx = ((n + 3) / 4) as u32;
        let ev0 = HipEvent::new();
        let ev1 = HipEvent::new();
        let mut total_ms = 0.0f64;
        for _ in 0..iters {
            evict();
            ev0.record(&stream);
            unsafe { fn_fp8.launch((gx, 1, 1), (128, 1, 1), 0, &stream, &mut args); }
            ev1.record(&stream);
            ev1.sync();
            total_ms += ev0.elapsed_ms(&ev1) as f64;
        }
        let avg_us = (total_ms * 1000.0) / iters as f64;
        let bytes = (n * k + n * 4 + k * 4 + n * 4) as f64;
        let gbps = bytes / (avg_us * 1e-6) / 1e9;
        println!(
            "[FP8 Dense QKV N=8192 K=2048] cold={:.1} us | {:.1} GB/s ({:.2} MB)",
            avg_us, gbps, bytes / 1e6
        );

        // BF16 Dense
        let w_bf16: Vec<u16> = (0..n * k).map(|_| 0x3F80u16).collect();
        let dw16 = GpuBuf::from_slice(&w_bf16);
        let mut pw16 = dw16.as_ptr();
        let mut args16: [*mut c_void; 5] = [
            (&mut pw16 as *mut *mut c_void) as *mut c_void,
            (&mut px as *mut *mut c_void) as *mut c_void,
            (&mut py as *mut *mut c_void) as *mut c_void,
            (&mut pn as *mut c_int) as *mut c_void,
            (&mut pk as *mut c_int) as *mut c_void,
        ];
        let mut total_ms16 = 0.0f64;
        for _ in 0..iters {
            evict();
            ev0.record(&stream);
            unsafe { fn_bf16.launch((gx, 1, 1), (128, 1, 1), 0, &stream, &mut args16); }
            ev1.record(&stream);
            ev1.sync();
            total_ms16 += ev0.elapsed_ms(&ev1) as f64;
        }
        let avg_us16 = (total_ms16 * 1000.0) / iters as f64;
        let bytes16 = (n * k * 2 + k * 4 + n * 4) as f64;
        let gbps16 = bytes16 / (avg_us16 * 1e-6) / 1e9;
        println!(
            "[BF16 Dense QKV N=8192 K=2048] cold={:.1} us | {:.1} GB/s ({:.2} MB)",
            avg_us16, gbps16, bytes16 / 1e6
        );
    }

    let _ = fn_nvfp4;
}
