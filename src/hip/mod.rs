// Pure Rust std-only HIP runtime for AMD gfx1151 (Strix Halo).
// Zero external crates, zero C++ host runtime — direct FFI to libamdhip64.so.7.

#![allow(dead_code)]

pub mod blaslt;
pub mod dflash;
pub mod mtp;
pub mod engine;
pub mod fast_ops;
pub mod pack;
pub mod ple;
pub mod weights;

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::marker::PhantomData;
use std::ptr;

pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;

extern "C" {
    fn hipGetDeviceCount(count: *mut c_int) -> c_int;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn hipGetErrorString(err: c_int) -> *const c_char;
    fn hipDeviceSynchronize() -> c_int;

    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn hipFree(ptr: *mut c_void) -> c_int;
    fn hipMemset(dst: *mut c_void, val: c_int, size_bytes: usize) -> c_int;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> c_int;
    fn hipHostFree(ptr: *mut c_void) -> c_int;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: c_int) -> c_int;
    fn hipMemcpyAsync(dst: *mut c_void, src: *const c_void, size: usize, kind: c_int, stream: *mut c_void) -> c_int;
    fn hipMemsetAsync(dst: *mut c_void, value: c_int, size: usize, stream: *mut c_void) -> c_int;

    fn hipStreamCreate(stream: *mut *mut c_void) -> c_int;
    fn hipStreamDestroy(stream: *mut c_void) -> c_int;
    fn hipStreamSynchronize(stream: *mut c_void) -> c_int;
    fn hipStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: c_uint) -> c_int;

    fn hipEventCreate(event: *mut *mut c_void) -> c_int;
    fn hipEventDestroy(event: *mut c_void) -> c_int;
    fn hipEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn hipEventSynchronize(event: *mut c_void) -> c_int;
    fn hipEventElapsedTime(ms: *mut f32, start: *mut c_void, stop: *mut c_void) -> c_int;

    fn hipModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> c_int;
    fn hipModuleUnload(module: *mut c_void) -> c_int;
    fn hipModuleGetFunction(
        func: *mut *mut c_void,
        module: *mut c_void,
        kname: *const c_char,
    ) -> c_int;
    fn hipModuleLaunchKernel(
        f: *mut c_void,
        gx: c_uint, gy: c_uint, gz: c_uint,
        bx: c_uint, by: c_uint, bz: c_uint,
        shared_mem: c_uint,
        stream: *mut c_void,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> c_int;

    fn hipStreamBeginCapture(stream: *mut c_void, mode: c_int) -> c_int;
    fn hipStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> c_int;
    fn hipGraphInstantiate(
        graph_exec: *mut *mut c_void,
        graph: *mut c_void,
        err_node: *mut *mut c_void,
        log_buf: *mut c_char,
        buf_size: usize,
    ) -> c_int;
    fn hipGraphLaunch(graph_exec: *mut c_void, stream: *mut c_void) -> c_int;
    fn hipGraphExecDestroy(graph_exec: *mut c_void) -> c_int;
    fn hipGraphDestroy(graph: *mut c_void) -> c_int;
}

#[inline]
pub fn hip_check(rc: c_int, op: &str) {
    if rc != 0 {
        let msg = unsafe {
            let p = hipGetErrorString(rc);
            if p.is_null() {
                "unknown hip error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        panic!("HIP error in {op}: code={rc} ({msg})");
    }
}

pub fn device_count() -> i32 {
    let mut n: c_int = 0;
    hip_check(unsafe { hipGetDeviceCount(&mut n) }, "hipGetDeviceCount");
    n
}

pub fn mem_info() -> (usize, usize) {
    let mut free = 0usize;
    let mut total = 0usize;
    hip_check(unsafe { hipMemGetInfo(&mut free, &mut total) }, "hipMemGetInfo");
    (free, total)
}

pub fn device_sync() {
    hip_check(unsafe { hipDeviceSynchronize() }, "hipDeviceSynchronize");
}

pub struct GpuBuf<T> {
    ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> GpuBuf<T> {
    pub fn alloc(len: usize) -> Self {
        let bytes = len * std::mem::size_of::<T>();
        let mut ptr: *mut c_void = ptr::null_mut();
        if bytes > 0 {
            hip_check(unsafe { hipMalloc(&mut ptr, bytes) }, "hipMalloc");
        }
        Self { ptr, len, _marker: PhantomData }
    }

    pub fn from_slice(src: &[T]) -> Self {
        let buf = Self::alloc(src.len());
        buf.copy_from_host(src);
        buf
    }

    pub fn zero(&self) {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 { hip_check(unsafe { hipMemset(self.ptr, 0, bytes) }, "hipMemset"); }
    }

    pub fn copy_from_host(&self, src: &[T]) {
        assert_eq!(src.len(), self.len);
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            hip_check(
                unsafe { hipMemcpy(self.ptr, src.as_ptr() as *const c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE) },
                "hipMemcpy H2D",
            );
        }
    }

    pub fn copy_to_host(&self, dst: &mut [T]) {
        assert_eq!(dst.len(), self.len);
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            hip_check(
                unsafe { hipMemcpy(dst.as_mut_ptr() as *mut c_void, self.ptr, bytes, HIP_MEMCPY_DEVICE_TO_HOST) },
                "hipMemcpy D2H",
            );
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn byte_offset(&self, offset_bytes: usize) -> *mut c_void {
        unsafe { (self.ptr as *mut u8).add(offset_bytes) as *mut c_void }
    }
}

impl<T> Drop for GpuBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { hipFree(self.ptr); }
        }
    }
}

pub struct HipStream {
    raw: *mut c_void,
}

impl HipStream {
    pub fn new() -> Self {
        let mut raw = ptr::null_mut();
        hip_check(unsafe { hipStreamCreate(&mut raw) }, "hipStreamCreate");
        Self { raw }
    }

    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn sync(&self) {
        hip_check(unsafe { hipStreamSynchronize(self.raw) }, "hipStreamSynchronize");
    }

    pub fn wait_event(&self, ev: &HipEvent) {
        hip_check(unsafe { hipStreamWaitEvent(self.raw, ev.raw, 0) }, "hipStreamWaitEvent");
    }

    pub unsafe fn memcpy_d2d_async(&self, dst: *mut c_void, src: *const c_void, bytes: usize) {
        hip_check(hipMemcpyAsync(dst, src, bytes, HIP_MEMCPY_DEVICE_TO_DEVICE, self.raw), "hipMemcpyAsync D2D");
    }

    pub fn begin_capture(&self) {
        hip_check(
            unsafe { hipStreamBeginCapture(self.raw, HIP_STREAM_CAPTURE_MODE_GLOBAL) },
            "hipStreamBeginCapture",
        );
    }

    pub fn end_capture(&self) -> HipGraphExec {
        let mut graph = ptr::null_mut();
        hip_check(unsafe { hipStreamEndCapture(self.raw, &mut graph) }, "hipStreamEndCapture");
        let mut exec = ptr::null_mut();
        hip_check(
            unsafe { hipGraphInstantiate(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0) },
            "hipGraphInstantiate",
        );
        hip_check(unsafe { hipGraphDestroy(graph) }, "hipGraphDestroy");
        HipGraphExec { raw: exec }
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { hipStreamDestroy(self.raw); }
        }
    }
}

pub struct HipGraphExec {
    raw: *mut c_void,
}

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) {
        hip_check(unsafe { hipGraphLaunch(self.raw, stream.raw()) }, "hipGraphLaunch");
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { hipGraphExecDestroy(self.raw); }
        }
    }
}

pub struct HipEvent {
    raw: *mut c_void,
}

impl HipEvent {
    pub fn new() -> Self {
        let mut raw = ptr::null_mut();
        hip_check(unsafe { hipEventCreate(&mut raw) }, "hipEventCreate");
        Self { raw }
    }

    pub fn record(&self, stream: &HipStream) {
        hip_check(unsafe { hipEventRecord(self.raw, stream.raw()) }, "hipEventRecord");
    }

    pub fn sync(&self) {
        hip_check(unsafe { hipEventSynchronize(self.raw) }, "hipEventSynchronize");
    }

    pub fn elapsed_ms(&self, stop: &HipEvent) -> f32 {
        let mut ms = 0.0f32;
        hip_check(unsafe { hipEventElapsedTime(&mut ms, self.raw, stop.raw) }, "hipEventElapsedTime");
        ms
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { hipEventDestroy(self.raw); }
        }
    }
}

pub struct HipModule {
    raw: *mut c_void,
}

impl HipModule {
    pub fn from_hsaco(bytes: &[u8]) -> Self {
        let mut raw = ptr::null_mut();
        hip_check(
            unsafe { hipModuleLoadData(&mut raw, bytes.as_ptr() as *const c_void) },
            "hipModuleLoadData",
        );
        Self { raw }
    }

    pub fn get_fn(&self, name: &str) -> HipFunction {
        let cname = CString::new(name).unwrap();
        let mut raw = ptr::null_mut();
        hip_check(
            unsafe { hipModuleGetFunction(&mut raw, self.raw, cname.as_ptr()) },
            &format!("hipModuleGetFunction({name})"),
        );
        HipFunction { raw }
    }
}

impl Drop for HipModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { hipModuleUnload(self.raw); }
        }
    }
}

#[derive(Clone, Copy)]
pub struct HipFunction {
    raw: *mut c_void,
}

impl HipFunction {
    #[inline]
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        stream: &HipStream,
        params: &mut [*mut c_void],
    ) {
        hip_check(
            hipModuleLaunchKernel(
                self.raw,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                shared_mem,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "hipModuleLaunchKernel",
        );
    }
}

/// Strix Halo zero-copy unified host/GPU buffer (`hipHostMalloc(0)`).
/// Measured at 233.4 GB/s GPU streaming read on gfx1151 — faster than hipMalloc
/// and directly accessible from Rust as `&[T]` / `&mut [T]` with zero memcpy.
pub struct UnifiedBuf<T> {
    ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> UnifiedBuf<T> {
    pub fn alloc(len: usize) -> Self {
        let bytes = len * std::mem::size_of::<T>();
        let mut ptr: *mut c_void = ptr::null_mut();
        if bytes > 0 {
            hip_check(unsafe { hipHostMalloc(&mut ptr, bytes, 0) }, "hipHostMalloc");
        }
        Self { ptr, len, _marker: PhantomData }
    }

    pub fn from_slice(src: &[T]) -> Self
    where
        T: Copy,
    {
        let mut buf = Self::alloc(src.len());
        buf.as_mut_slice().copy_from_slice(src);
        buf
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len) }
        }
    }
}

impl<T> Drop for UnifiedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { hipHostFree(self.ptr); }
        }
    }
}

pub mod openai;
