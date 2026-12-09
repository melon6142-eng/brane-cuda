// Pure Rust std-only dynamic wrapper for AMD libhipblaslt.so.1 (BF16 WMMA 26-38.6 TFLOPS on gfx1151 / gfx1201).
// Zero external crates, zero C++ headers, zero Python.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};

const RTLD_LAZY: c_int = 1;
const RTLD_GLOBAL: c_int = 256;

const HIP_R_32F: c_int = 0;
const HIP_R_16BF: c_int = 14;
const HIPBLAS_COMPUTE_32F: c_int = 2;
const HIPBLAS_OP_N: c_int = 111;
const HIPBLAS_OP_T: c_int = 112;
const HIPBLASLT_MATMUL_DESC_TRANSA: c_int = 0;
const HIPBLASLT_MATMUL_DESC_TRANSB: c_int = 1;
const HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type FnCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type FnDescCreate = unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> c_int;
type FnDescSetAttr = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
type FnLayoutCreate = unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> c_int;
type FnLayoutSetAttr = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
type FnPrefCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type FnPrefSetAttr = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
type FnGetHeuristic = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, c_int, *mut c_void, *mut c_int,
) -> c_int;
type FnMatmul = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *const c_void,
    *const c_void, *mut c_void,
    *const c_void, *mut c_void,
    *const c_void,
    *const c_void, *mut c_void,
    *mut c_void, *mut c_void,
    *const c_void, *mut c_void, usize, *mut c_void,
) -> c_int;

struct Plan {
    desc: *mut c_void,
    lay_a: *mut c_void,
    lay_b: *mut c_void,
    lay_c: *mut c_void,
    heur: [u8; 512],
}

pub struct HipBlasLt {
    handle: *mut c_void,
    pref: *mut c_void,
    ws_ptr: *mut c_void,
    ws_bytes: usize,
    fn_desc_create: FnDescCreate,
    fn_desc_set: FnDescSetAttr,
    fn_lay_create: FnLayoutCreate,
    fn_lay_set: FnLayoutSetAttr,
    fn_get_heur: FnGetHeuristic,
    fn_matmul: FnMatmul,
    plans: HashMap<(usize, usize, usize, usize), Plan>,
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(lib, c.as_ptr());
    if p.is_null() {
        return Err(format!("dlsym failed for {name}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

impl HipBlasLt {
    pub fn try_new(ws_ptr: *mut c_void, ws_bytes: usize) -> Result<Self, String> {
        let candidates = [
            "libhipblaslt.so.1",
            "libhipblaslt.so",
            "/opt/rocm/lib/libhipblaslt.so.1",
            "/home/evo/.venvs/inkling-halo/lib/python3.12/site-packages/_rocm_sdk_libraries/lib/libhipblaslt.so.1",
        ];
        let mut lib = std::ptr::null_mut();
        for path in &candidates {
            let c = CString::new(*path).unwrap();
            let h = unsafe { dlopen(c.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) };
            if !h.is_null() {
                lib = h;
                break;
            }
        }
        if lib.is_null() {
            return Err("libhipblaslt.so.1 not found".to_string());
        }

        unsafe {
            let fn_create: FnCreate = load_sym(lib, "hipblasLtCreate")?;
            let fn_desc_create: FnDescCreate = load_sym(lib, "hipblasLtMatmulDescCreate")?;
            let fn_desc_set: FnDescSetAttr = load_sym(lib, "hipblasLtMatmulDescSetAttribute")?;
            let fn_lay_create: FnLayoutCreate = load_sym(lib, "hipblasLtMatrixLayoutCreate")?;
            let fn_lay_set: FnLayoutSetAttr = load_sym(lib, "hipblasLtMatrixLayoutSetAttribute")?;
            let fn_pref_create: FnPrefCreate = load_sym(lib, "hipblasLtMatmulPreferenceCreate")?;
            let fn_pref_set: FnPrefSetAttr = load_sym(lib, "hipblasLtMatmulPreferenceSetAttribute")?;
            let fn_get_heur: FnGetHeuristic = load_sym(lib, "hipblasLtMatmulAlgoGetHeuristic")?;
            let fn_matmul: FnMatmul = load_sym(lib, "hipblasLtMatmul")?;

            let mut handle = std::ptr::null_mut();
            let rc = fn_create(&mut handle);
            if rc != 0 {
                return Err(format!("hipblasLtCreate failed rc={rc}"));
            }
            let mut pref = std::ptr::null_mut();
            let rc = fn_pref_create(&mut pref);
            if rc != 0 {
                return Err(format!("hipblasLtMatmulPreferenceCreate failed rc={rc}"));
            }
            let rc = fn_pref_set(
                pref,
                HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws_bytes as *const usize) as *const c_void,
                std::mem::size_of::<usize>(),
            );
            if rc != 0 {
                return Err(format!("hipblasLtMatmulPreferenceSetAttribute failed rc={rc}"));
            }

            Ok(Self {
                handle,
                pref,
                ws_ptr,
                ws_bytes,
                fn_desc_create,
                fn_desc_set,
                fn_lay_create,
                fn_lay_set,
                fn_get_heur,
                fn_matmul,
                plans: HashMap::new(),
            })
        }
    }

    /// Computes row-major C[M, N] = A[M, K] @ B[N, K]^T (all BF16, FP32 accumulate) on `stream`.
    /// Column-major equivalent: C_col(N, M) = B_col(K, N)^T @ A_col(K, M).
    pub unsafe fn gemm_bf16_nt(
        &mut self,
        a_bf16: *const c_void, // [M, K] row-major BF16
        b_bf16: *const c_void, // [N, K] row-major BF16
        c_bf16: *mut c_void,   // [M, N] row-major BF16
        m: usize,
        n: usize,
        k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let key = (1usize, m, n, k);
        if !self.plans.contains_key(&key) {
            let mut desc = std::ptr::null_mut();
            let rc = (self.fn_desc_create)(&mut desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            if rc != 0 { return Err(format!("desc create rc={rc}")); }
            let op_t = HIPBLAS_OP_T;
            let op_n = HIPBLAS_OP_N;
            (self.fn_desc_set)(desc, HIPBLASLT_MATMUL_DESC_TRANSA, (&op_t as *const c_int) as *const c_void, 4);
            (self.fn_desc_set)(desc, HIPBLASLT_MATMUL_DESC_TRANSB, (&op_n as *const c_int) as *const c_void, 4);

            let mut lay_a = std::ptr::null_mut();
            let mut lay_b = std::ptr::null_mut();
            let mut lay_c = std::ptr::null_mut();
            (self.fn_lay_create)(&mut lay_a, HIP_R_16BF, k as u64, n as u64, k as i64);
            (self.fn_lay_create)(&mut lay_b, HIP_R_16BF, k as u64, m as u64, k as i64);
            (self.fn_lay_create)(&mut lay_c, HIP_R_16BF, n as u64, m as u64, n as i64);

            let mut heur = [0u8; 512];
            let mut ret_cnt: c_int = 0;
            let rc = (self.fn_get_heur)(
                self.handle, desc, lay_a, lay_b, lay_c, lay_c,
                self.pref, 1, heur.as_mut_ptr() as *mut c_void, &mut ret_cnt,
            );
            if rc != 0 || ret_cnt < 1 {
                return Err(format!("heuristic failed rc={rc} cnt={ret_cnt} for ({m},{n},{k})"));
            }
            self.plans.insert(key, Plan { desc, lay_a, lay_b, lay_c, heur });
        }

        let plan = self.plans.get(&key).unwrap();
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let rc = (self.fn_matmul)(
            self.handle,
            plan.desc,
            (&alpha as *const f32) as *const c_void,
            b_bf16, plan.lay_a,
            a_bf16, plan.lay_b,
            (&beta as *const f32) as *const c_void,
            c_bf16, plan.lay_c,
            c_bf16, plan.lay_c,
            plan.heur.as_ptr() as *const c_void,
            self.ws_ptr,
            self.ws_bytes,
            stream,
        );
        if rc != 0 {
            return Err(format!("hipblasLtMatmul failed rc={rc} for ({m},{n},{k})"));
        }
        Ok(())
    }

    /// Strided-batched row-major C[B, M, N] = A[B, M, K] @ B[B, N, K]^T (all BF16, FP32 accumulate).
    pub unsafe fn gemm_bf16_nt_batched(
        &mut self,
        a_bf16: *const c_void,
        b_bf16: *const c_void,
        c_bf16: *mut c_void,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let key = (batch, m, n, k);
        if !self.plans.contains_key(&key) {
            let mut desc = std::ptr::null_mut();
            let rc = (self.fn_desc_create)(&mut desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            if rc != 0 { return Err(format!("desc create rc={rc}")); }
            let op_t = HIPBLAS_OP_T;
            let op_n = HIPBLAS_OP_N;
            (self.fn_desc_set)(desc, HIPBLASLT_MATMUL_DESC_TRANSA, (&op_t as *const c_int) as *const c_void, 4);
            (self.fn_desc_set)(desc, HIPBLASLT_MATMUL_DESC_TRANSB, (&op_n as *const c_int) as *const c_void, 4);

            let mut lay_a = std::ptr::null_mut();
            let mut lay_b = std::ptr::null_mut();
            let mut lay_c = std::ptr::null_mut();
            (self.fn_lay_create)(&mut lay_a, HIP_R_16BF, k as u64, n as u64, k as i64);
            (self.fn_lay_create)(&mut lay_b, HIP_R_16BF, k as u64, m as u64, k as i64);
            (self.fn_lay_create)(&mut lay_c, HIP_R_16BF, n as u64, m as u64, n as i64);

            let bc = batch as c_int;
            let sa = (n * k) as i64;
            let sb = (m * k) as i64;
            let sc = (m * n) as i64;
            (self.fn_lay_set)(lay_a, 0, (&bc as *const c_int) as *const c_void, 4);
            (self.fn_lay_set)(lay_a, 1, (&sa as *const i64) as *const c_void, 8);
            (self.fn_lay_set)(lay_b, 0, (&bc as *const c_int) as *const c_void, 4);
            (self.fn_lay_set)(lay_b, 1, (&sb as *const i64) as *const c_void, 8);
            (self.fn_lay_set)(lay_c, 0, (&bc as *const c_int) as *const c_void, 4);
            (self.fn_lay_set)(lay_c, 1, (&sc as *const i64) as *const c_void, 8);

            let mut heur = [0u8; 512];
            let mut ret_cnt: c_int = 0;
            let rc = (self.fn_get_heur)(
                self.handle, desc, lay_a, lay_b, lay_c, lay_c,
                self.pref, 1, heur.as_mut_ptr() as *mut c_void, &mut ret_cnt,
            );
            if rc != 0 || ret_cnt < 1 {
                return Err(format!("batched heuristic failed rc={rc} cnt={ret_cnt} for ({batch},{m},{n},{k})"));
            }
            self.plans.insert(key, Plan { desc, lay_a, lay_b, lay_c, heur });
        }
        let plan = self.plans.get(&key).unwrap();
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let rc = (self.fn_matmul)(
            self.handle, plan.desc, (&alpha as *const f32) as *const c_void,
            b_bf16, plan.lay_a, a_bf16, plan.lay_b,
            (&beta as *const f32) as *const c_void,
            c_bf16, plan.lay_c, c_bf16, plan.lay_c,
            plan.heur.as_ptr() as *const c_void, self.ws_ptr, self.ws_bytes, stream,
        );
        if rc != 0 { return Err(format!("hipblasLtMatmul batched rc={rc}")); }
        Ok(())
    }

    /// Computes row-major C[M, N] = A[M, K] @ B[K, N] (NO transpose on B!) all BF16, FP32 accumulate.
    /// Column-major equivalent: C_col(N, M) = B_col(N, K) @ A_col(K, M) (OP_N, OP_N).
    pub unsafe fn gemm_bf16_nn(
        &mut self,
        a_bf16: *const c_void, // [M, K] row-major BF16
        b_bf16: *const c_void, // [K, N] row-major BF16
        c_bf16: *mut c_void,   // [M, N] row-major BF16
        m: usize,
        n: usize,
        k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let key = (999999usize, m, n, k);
        if !self.plans.contains_key(&key) {
            let mut desc = std::ptr::null_mut();
            let rc = (self.fn_desc_create)(&mut desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            if rc != 0 { return Err(format!("desc create nn rc={rc}")); }
            let op_n = HIPBLAS_OP_N;
            (self.fn_desc_set)(desc, HIPBLASLT_MATMUL_DESC_TRANSA, (&op_n as *const c_int) as *const c_void, 4);
            (self.fn_desc_set)(desc, HIPBLASLT_MATMUL_DESC_TRANSB, (&op_n as *const c_int) as *const c_void, 4);

            let mut lay_a = std::ptr::null_mut();
            let mut lay_b = std::ptr::null_mut();
            let mut lay_c = std::ptr::null_mut();
            (self.fn_lay_create)(&mut lay_a, HIP_R_16BF, n as u64, k as u64, n as i64);
            (self.fn_lay_create)(&mut lay_b, HIP_R_16BF, k as u64, m as u64, k as i64);
            (self.fn_lay_create)(&mut lay_c, HIP_R_16BF, n as u64, m as u64, n as i64);

            let mut heur = [0u8; 512];
            let mut ret_cnt: c_int = 0;
            let rc = (self.fn_get_heur)(
                self.handle, desc, lay_a, lay_b, lay_c, lay_c,
                self.pref, 1, heur.as_mut_ptr() as *mut c_void, &mut ret_cnt,
            );
            if rc != 0 || ret_cnt < 1 {
                return Err(format!("nn heuristic failed rc={rc} cnt={ret_cnt} for ({m},{n},{k})"));
            }
            self.plans.insert(key, Plan { desc, lay_a, lay_b, lay_c, heur });
        }
        let plan = self.plans.get(&key).unwrap();
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let rc = (self.fn_matmul)(
            self.handle, plan.desc, (&alpha as *const f32) as *const c_void,
            b_bf16, plan.lay_a, a_bf16, plan.lay_b,
            (&beta as *const f32) as *const c_void,
            c_bf16, plan.lay_c, c_bf16, plan.lay_c,
            plan.heur.as_ptr() as *const c_void, self.ws_ptr, self.ws_bytes, stream,
        );
        if rc != 0 { return Err(format!("hipblasLtMatmul nn rc={rc}")); }
        Ok(())
    }
}
