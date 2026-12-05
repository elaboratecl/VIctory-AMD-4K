//! Project Native Leap — Leap 3: Live RX 6800 ReBAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`)
//! & Direct Pool-4 / Pool-2 Hardware Capability, Bandwidth & Coherency Probe.
//!
//! Run with:
//! `cargo test -p victory-gpu --test leap3_rebar_probe --offline --locked -- --nocapture`

#![cfg(windows)]
#![allow(clippy::too_many_lines)]

use std::ffi::{CStr, CString, c_void};
use std::mem::{ManuallyDrop, size_of, size_of_val};
use std::path::PathBuf;
use std::time::Instant;

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, PCSTR, s};
use windows_sys::Win32::System::Memory as mem;

const MIB: u64 = 1 << 20;
const KIB: u64 = 1 << 10;

/// Compute shader that reads `num_vec4` `uint4` elements from `ByteAddressBuffer`
/// (`t0`) with 4 coalesced `Load4` calls per thread (64 bytes/thread, 4 KiB/wave64)
/// and writes a single reduced checksum per dispatch group so output traffic is
/// negligible while the shader compiler cannot eliminate any read.
const BW_READ_CS_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint num_vec4;
    uint stride_vec4;
    uint seed;
    uint mode;
};

ByteAddressBuffer src_buf : register(t0);
RWByteAddressBuffer dst_out : register(u0);

groupshared uint s_acc[256];

[RootSignature(RS)]
[numthreads(256, 1, 1)]
void cs_bw(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint base = dtid.x * 4u;
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    if (base + 3u < num_vec4) {
        acc ^= src_buf.Load4((base + 0u) * 16u);
        acc ^= src_buf.Load4((base + 1u) * 16u);
        acc ^= src_buf.Load4((base + 2u) * 16u);
        acc ^= src_buf.Load4((base + 3u) * 16u);
    }
    s_acc[gtid.x] = acc.x ^ acc.y ^ acc.z ^ acc.w;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (gtid.x < s) {
            s_acc[gtid.x] ^= s_acc[gtid.x + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gtid.x == 0u) {
        dst_out.Store((gid.x & 1023u) * 4u, s_acc[0]);
    }
}
"#;

/// Compute shader for zero-copy CPU->GPU coherency verification AND GPU->CPU UAV
/// writeback verification:
/// - `mode == 0`: reads `num_dwords` dwords from `t0`, compares each dword against
///   `(seed ^ (idx * 0x85EBCA6Bu))`, accumulates exact XOR checksum + mismatch count
///   into `u0` (`[0] = mismatches`, `[1] = xor_sum`).
/// - `mode == 1`: writes `(seed ^ (idx * 0x27D4EB2Du))` into `u0` for `num_dwords` dwords.
const COHERENCY_CS_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint num_dwords;
    uint seed;
    uint mode;
    uint pad;
};

ByteAddressBuffer src_buf : register(t0);
RWByteAddressBuffer rw_buf : register(u0);

[RootSignature(RS)]
[numthreads(256, 1, 1)]
void cs_coherency(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= num_dwords) {
        return;
    }
    if (mode == 0u) {
        uint got = src_buf.Load(idx * 4u);
        uint expected = seed ^ (idx * 0x85EBCA6Bu);
        if (got != expected) {
            uint old_val;
            rw_buf.InterlockedAdd(0u, 1u, old_val);
        }
        if ((idx & 255u) == 0u) {
            uint old_xor;
            rw_buf.InterlockedXor(4u, got, old_xor);
        }
    } else {
        uint val = seed ^ (idx * 0x27D4EB2Du);
        rw_buf.Store(idx * 4u, val);
    }
}
"#;

struct ProbeDevice {
    runtime_label: String,
    _factory: Option<ID3D12DeviceFactory>,
    adapter: IDXGIAdapter3,
    device: ID3D12Device9,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList7,
    fence: ID3D12Fence,
    fence_event: HANDLE,
    fence_value: u64,
    timestamp_freq: u64,
}

impl Drop for ProbeDevice {
    fn drop(&mut self) {
        self.wait_idle();
        unsafe {
            let _ = CloseHandle(self.fence_event);
        }
    }
}

fn create_adapter_and_device() -> (String, Option<ID3D12DeviceFactory>, IDXGIAdapter3, ID3D12Device9)
{
    let factory: IDXGIFactory6 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
        .expect("CreateDXGIFactory2 failed");

    let adapter1: IDXGIAdapter1 = unsafe {
        factory
            .EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            .or_else(|_| factory.EnumAdapters1(0))
    }
    .expect("No DXGI adapter found");
    let adapter: IDXGIAdapter3 = adapter1.cast().expect("IDXGIAdapter3 cast failed");

    let mut device_factory: Option<ID3D12DeviceFactory> = None;
    let mut runtime_label = String::from("Windows 11 Inbox D3D12Core.dll");
    let agility_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("VIctory-Launcher")
        .join("D3D12");

    let device: ID3D12Device9 = if agility_dir.join("D3D12Core.dll").exists() {
        let dir_str = agility_dir
            .canonicalize()
            .unwrap_or(agility_dir)
            .to_string_lossy()
            .into_owned();
        let clean_dir = dir_str.strip_prefix(r"\\?\").unwrap_or(&dir_str).to_owned();
        let c_dir = CString::new(clean_dir.clone()).expect("valid CString path");

        let cfg_res: windows::core::Result<ID3D12SDKConfiguration1> = unsafe {
            let mut cfg: Option<ID3D12SDKConfiguration1> = None;
            D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut cfg).map(|()| cfg.unwrap())
        };

        match cfg_res.and_then(|cfg| unsafe {
            cfg.CreateDeviceFactory::<_, ID3D12DeviceFactory>(620, PCSTR(c_dir.as_ptr().cast()))
        }) {
            Ok(df) => {
                let mut dev: Option<ID3D12Device9> = None;
                let res = unsafe { df.CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev) };
                match res {
                    Ok(()) => {
                        runtime_label = format!("Agility SDK 1.620 ({clean_dir})");
                        device_factory = Some(df);
                        dev.expect("ID3D12Device9 from Agility SDK")
                    }
                    Err(e) => {
                        eprintln!(
                            "[warn] Agility SDK CreateDevice failed ({e}); falling back to inbox D3D12"
                        );
                        let mut d: Option<ID3D12Device9> = None;
                        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut d) }
                            .expect("D3D12CreateDevice fallback failed");
                        d.expect("ID3D12Device9 fallback")
                    }
                }
            }
            Err(e) => {
                eprintln!(
                    "[warn] ID3D12SDKConfiguration1::CreateDeviceFactory(620) failed ({e}); falling back to inbox D3D12"
                );
                let mut d: Option<ID3D12Device9> = None;
                unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut d) }
                    .expect("D3D12CreateDevice fallback failed");
                d.expect("ID3D12Device9 fallback")
            }
        }
    } else {
        let mut d: Option<ID3D12Device9> = None;
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut d) }
            .expect("D3D12CreateDevice failed");
        d.expect("ID3D12Device9")
    };

    (runtime_label, device_factory, adapter, device)
}

impl ProbeDevice {
    fn new() -> Self {
        let (runtime_label, device_factory, adapter, device) = create_adapter_and_device();

        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        let queue: ID3D12CommandQueue =
            unsafe { device.CreateCommandQueue(&queue_desc) }.expect("CreateCommandQueue");
        let timestamp_freq =
            unsafe { queue.GetTimestampFrequency() }.expect("GetTimestampFrequency");

        let allocator: ID3D12CommandAllocator = unsafe {
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
        .expect("CreateCommandAllocator");

        let list: ID3D12GraphicsCommandList7 = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .expect("CreateCommandList");
        unsafe { list.Close() }.expect("initial list.Close");

        let fence: ID3D12Fence =
            unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("CreateFence");
        let fence_event = unsafe { CreateEventW(None, false, false, None) }.expect("CreateEventW");

        Self {
            runtime_label,
            _factory: device_factory,
            adapter,
            device,
            queue,
            allocator,
            list,
            fence,
            fence_event,
            fence_value: 0,
            timestamp_freq,
        }
    }

    fn query_mem(&self, group: DXGI_MEMORY_SEGMENT_GROUP) -> DXGI_QUERY_VIDEO_MEMORY_INFO {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        unsafe {
            self.adapter
                .QueryVideoMemoryInfo(0, group, &mut info)
                .expect("QueryVideoMemoryInfo");
        }
        info
    }

    fn reset_list(&mut self) {
        unsafe {
            self.allocator.Reset().expect("allocator.Reset");
            self.list.Reset(&self.allocator, None).expect("list.Reset");
        }
    }

    fn submit_and_wait(&mut self) {
        unsafe {
            self.list.Close().expect("list.Close");
            let cmd_list: ID3D12CommandList = self.list.cast().expect("cast ID3D12CommandList");
            self.queue.ExecuteCommandLists(&[Some(cmd_list)]);
            self.fence_value += 1;
            self.queue
                .Signal(&self.fence, self.fence_value)
                .expect("queue.Signal");
            if self.fence.GetCompletedValue() < self.fence_value {
                self.fence
                    .SetEventOnCompletion(self.fence_value, self.fence_event)
                    .expect("SetEventOnCompletion");
                WaitForSingleObject(self.fence_event, INFINITE);
            }
        }
    }

    fn wait_idle(&mut self) {
        unsafe {
            self.fence_value += 1;
            if self.queue.Signal(&self.fence, self.fence_value).is_ok()
                && self.fence.GetCompletedValue() < self.fence_value
            {
                let _ = self
                    .fence
                    .SetEventOnCompletion(self.fence_value, self.fence_event);
                WaitForSingleObject(self.fence_event, INFINITE);
            }
        }
    }
}

fn buffer_desc(size: u64, uav: bool) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
    }
}

fn heap_props_typed(heap_type: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

fn heap_props_custom_l1_wc() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L1,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

fn create_committed_buf(
    device: &ID3D12Device9,
    props: &D3D12_HEAP_PROPERTIES,
    size: u64,
    uav: bool,
    initial_state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let desc = buffer_desc(size, uav);
    let mut res: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial_state,
            None,
            &mut res,
        )?;
    }
    Ok(res.expect("CreateCommittedResource returned None"))
}

fn compile_cs_pso(
    device: &ID3D12Device9,
    source: &str,
    entry: PCSTR,
) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let mut code: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    let hr = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            None,
            None,
            None,
            entry,
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut err),
        )
    };
    if let Err(e) = hr {
        let msg = err.map_or_else(String::new, |b| unsafe {
            CStr::from_ptr(b.GetBufferPointer().cast())
                .to_string_lossy()
                .into_owned()
        });
        panic!("D3DCompile failed: {e}\n{msg}");
    }
    let blob = code.expect("compiled blob");
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    let rs: ID3D12RootSignature =
        unsafe { device.CreateRootSignature(0, bytes) }.expect("CreateRootSignature");
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(rs.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        },
        NodeMask: 0,
        CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
        Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
    };
    let pso: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&pso_desc) }.expect("CreateComputePipelineState");
    let _ = ManuallyDrop::into_inner(pso_desc.pRootSignature);
    (rs, pso)
}

/// Tight hand-assembled AVX2 non-temporal write loop (`vmovdqu` + `vmovntdq`, 128 B/iter + `sfence`),
/// immune to debug-profile (`opt-level = 0`) stack-spill overhead.
#[cfg(target_arch = "x86_64")]
unsafe fn avx2_stream_write(dst: *mut u8, src: *const u8, len: usize) {
    let count = len / 128;
    if count == 0 {
        return;
    }
    unsafe {
        std::arch::asm!(
            "2:",
            "vmovdqu ymm0, [{src}]",
            "vmovdqu ymm1, [{src} + 32]",
            "vmovdqu ymm2, [{src} + 64]",
            "vmovdqu ymm3, [{src} + 96]",
            "vmovntdq [{dst}], ymm0",
            "vmovntdq [{dst} + 32], ymm1",
            "vmovntdq [{dst} + 64], ymm2",
            "vmovntdq [{dst} + 96], ymm3",
            "add {src}, 128",
            "add {dst}, 128",
            "dec {cnt}",
            "jnz 2b",
            "sfence",
            "vzeroupper",
            src = inout(reg) src => _,
            dst = inout(reg) dst => _,
            cnt = inout(reg) count => _,
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            out("ymm3") _,
            options(nostack),
        );
    }
}

/// Tight hand-assembled AVX2 regular store write loop (`vmovdqu` -> `vmovdqu`, 128 B/iter + `sfence`).
#[cfg(target_arch = "x86_64")]
unsafe fn avx2_store_write(dst: *mut u8, src: *const u8, len: usize) {
    let count = len / 128;
    if count == 0 {
        return;
    }
    unsafe {
        std::arch::asm!(
            "2:",
            "vmovdqu ymm0, [{src}]",
            "vmovdqu ymm1, [{src} + 32]",
            "vmovdqu ymm2, [{src} + 64]",
            "vmovdqu ymm3, [{src} + 96]",
            "vmovdqu [{dst}], ymm0",
            "vmovdqu [{dst} + 32], ymm1",
            "vmovdqu [{dst} + 64], ymm2",
            "vmovdqu [{dst} + 96], ymm3",
            "add {src}, 128",
            "add {dst}, 128",
            "dec {cnt}",
            "jnz 2b",
            "sfence",
            "vzeroupper",
            src = inout(reg) src => _,
            dst = inout(reg) dst => _,
            cnt = inout(reg) count => _,
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            out("ymm3") _,
            options(nostack),
        );
    }
}

/// Tight hand-assembled AVX2 regular load loop (`vmovdqu` + `vpxor`, 64 B/iter).
#[cfg(target_arch = "x86_64")]
unsafe fn avx2_regular_read(src: *const u8, len: usize) -> u64 {
    let count = len / 64;
    if count == 0 {
        return 0;
    }
    let out: u64;
    unsafe {
        std::arch::asm!(
            "vpxor ymm0, ymm0, ymm0",
            "vpxor ymm1, ymm1, ymm1",
            "2:",
            "vmovdqu ymm2, [{src}]",
            "vmovdqu ymm3, [{src} + 32]",
            "vpxor ymm0, ymm0, ymm2",
            "vpxor ymm1, ymm1, ymm3",
            "add {src}, 64",
            "dec {cnt}",
            "jnz 2b",
            "vpxor ymm0, ymm0, ymm1",
            "vmovq {out}, xmm0",
            "vzeroupper",
            src = inout(reg) src => _,
            cnt = inout(reg) count => _,
            out = out(reg) out,
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            out("ymm3") _,
            options(nostack),
        );
    }
    out
}

/// Tight hand-assembled AVX2 streaming WC load loop (`vmovntdqa` + `vpxor`, 64 B/iter).
/// Note: `src` must be 32-byte aligned (all D3D12 `Map()` pointers are >= 64 KiB aligned).
#[cfg(target_arch = "x86_64")]
unsafe fn avx2_stream_read_ntdqa(src: *const u8, len: usize) -> u64 {
    let count = len / 64;
    if count == 0 {
        return 0;
    }
    let out: u64;
    unsafe {
        std::arch::asm!(
            "vpxor ymm0, ymm0, ymm0",
            "vpxor ymm1, ymm1, ymm1",
            "2:",
            "vmovntdqa ymm2, [{src}]",
            "vmovntdqa ymm3, [{src} + 32]",
            "vpxor ymm0, ymm0, ymm2",
            "vpxor ymm1, ymm1, ymm3",
            "add {src}, 64",
            "dec {cnt}",
            "jnz 2b",
            "vpxor ymm0, ymm0, ymm1",
            "vmovq {out}, xmm0",
            "vzeroupper",
            src = inout(reg) src => _,
            cnt = inout(reg) count => _,
            out = out(reg) out,
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            out("ymm3") _,
            options(nostack),
        );
    }
    out
}

/// Tight hand-assembled scalar 64-bit load loop (`mov` + `xor`, 32 B/iter).
#[cfg(target_arch = "x86_64")]
unsafe fn scalar_u64_read(src: *const u8, len: usize) -> u64 {
    let count = len / 32;
    if count == 0 {
        return 0;
    }
    let mut acc: u64 = 0;
    unsafe {
        std::arch::asm!(
            "2:",
            "xor {acc}, [{src}]",
            "xor {acc}, [{src} + 8]",
            "xor {acc}, [{src} + 16]",
            "xor {acc}, [{src} + 24]",
            "add {src}, 32",
            "dec {cnt}",
            "jnz 2b",
            src = inout(reg) src => _,
            cnt = inout(reg) count => _,
            acc = inout(reg) acc,
            options(nostack),
        );
    }
    acc
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn fmt_mib(bytes: u64) -> f64 {
    bytes as f64 / MIB as f64
}

fn fmt_protect(p: u32) -> String {
    let mut parts = Vec::new();
    match p & 0xFF {
        0x01 => parts.push("NOACCESS"),
        0x02 => parts.push("READONLY"),
        0x04 => parts.push("READWRITE"),
        0x08 => parts.push("WRITECOPY"),
        0x10 => parts.push("EXECUTE"),
        0x20 => parts.push("EXECUTE_READ"),
        0x40 => parts.push("EXECUTE_READWRITE"),
        _ => parts.push("OTHER"),
    }
    if p & 0x100 != 0 {
        parts.push("GUARD");
    }
    if p & 0x200 != 0 {
        parts.push("NOCACHE");
    }
    if p & 0x400 != 0 {
        parts.push("WRITECOMBINE");
    }
    format!("0x{p:04x} ({})", parts.join("|"))
}

fn fmt_mem_type(t: u32) -> &'static str {
    match t {
        0x20000 => "MEM_PRIVATE",
        0x40000 => "MEM_MAPPED",
        0x1000000 => "MEM_IMAGE",
        _ => "MEM_OTHER",
    }
}

fn probe_capabilities(dev: &ProbeDevice) -> (bool, bool, u32) {
    println!("=========================================================================");
    println!("1. D3D12 ADAPTER & HARDWARE CAPABILITY PROBE");
    println!("=========================================================================");
    println!("Runtime              : {}", dev.runtime_label);
    println!("GPU Timestamp Freq   : {} Hz", dev.timestamp_freq);

    let desc = unsafe { dev.adapter.GetDesc1() }.expect("GetDesc1");
    let name_end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let adapter_name = String::from_utf16_lossy(&desc.Description[..name_end]);
    println!("Adapter              : {adapter_name}");
    println!(
        "Vendor/Device/SubSys : 0x{:04x} / 0x{:04x} / 0x{:08x} (rev {})",
        desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision
    );
    println!(
        "DXGI Dedicated VRAM  : {:.1} MiB ({} bytes)",
        fmt_mib(desc.DedicatedVideoMemory as u64),
        desc.DedicatedVideoMemory
    );
    println!(
        "DXGI Shared SysMem   : {:.1} MiB ({} bytes)",
        fmt_mib(desc.SharedSystemMemory as u64),
        desc.SharedSystemMemory
    );

    let local = dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
    let nonlocal = dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
    println!(
        "DXGI LOCAL  (VRAM)   : Budget = {:.1} MiB | CurrentUsage = {:.1} MiB | AvailReserve = {:.1} MiB",
        fmt_mib(local.Budget),
        fmt_mib(local.CurrentUsage),
        fmt_mib(local.AvailableForReservation)
    );
    println!(
        "DXGI NON_LOCAL (RAM) : Budget = {:.1} MiB | CurrentUsage = {:.1} MiB | AvailReserve = {:.1} MiB",
        fmt_mib(nonlocal.Budget),
        fmt_mib(nonlocal.CurrentUsage),
        fmt_mib(nonlocal.AvailableForReservation)
    );

    let mut arch1 = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
    let arch_ok = unsafe {
        dev.device.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE1,
            (&raw mut arch1).cast(),
            size_of_val(&arch1) as u32,
        )
    }
    .is_ok();
    println!(
        "ARCHITECTURE1        : ok={arch_ok} UMA={} CacheCoherentUMA={} IsolatedMMU={} TileBasedRenderer={}",
        arch1.UMA.as_bool(),
        arch1.CacheCoherentUMA.as_bool(),
        arch1.IsolatedMMU.as_bool(),
        arch1.TileBasedRenderer.as_bool()
    );

    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    let opts_ok = unsafe {
        dev.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut opts).cast(),
            size_of_val(&opts) as u32,
        )
    }
    .is_ok();
    println!(
        "D3D12_OPTIONS        : ok={opts_ok} ResourceHeapTier={} TiledResourcesTier={} ResourceBindingTier={} CrossAdapterRowMajor={}",
        opts.ResourceHeapTier.0,
        opts.TiledResourcesTier.0,
        opts.ResourceBindingTier.0,
        opts.CrossAdapterRowMajorTextureSupported.as_bool()
    );

    let mut opts12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    let opts12_ok = unsafe {
        dev.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS12,
            (&raw mut opts12).cast(),
            size_of_val(&opts12) as u32,
        )
    }
    .is_ok();
    println!(
        "D3D12_OPTIONS12      : ok={opts12_ok} EnhancedBarriersSupported={} RelaxedFormatCasting={}",
        opts12.EnhancedBarriersSupported.as_bool(),
        opts12.RelaxedFormatCastingSupported.as_bool()
    );

    let mut opts16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    let opts16_ok = unsafe {
        dev.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            (&raw mut opts16).cast(),
            size_of_val(&opts16) as u32,
        )
    }
    .is_ok();
    let gpu_upload_supported = opts16_ok && opts16.GPUUploadHeapSupported.as_bool();
    println!(
        "D3D12_OPTIONS16      : ok={opts16_ok} GPUUploadHeapSupported={} DynamicDepthBias={}",
        gpu_upload_supported,
        opts16.DynamicDepthBiasSupported.as_bool()
    );

    let mut opts19 = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    let opts19_ok = unsafe {
        dev.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS19,
            (&raw mut opts19).cast(),
            size_of_val(&opts19) as u32,
        )
    }
    .is_ok();
    println!(
        "D3D12_OPTIONS19      : ok={opts19_ok} MaxViewDescHeapSize={} MaxSamplerDescHeapSize={} ComputeOnlyCustomHeap={}",
        opts19.MaxViewDescriptorHeapSize,
        opts19.MaxSamplerDescriptorHeapSize,
        opts19.ComputeOnlyCustomHeapSupported.as_bool()
    );

    let custom_l1_props = unsafe {
        dev.device
            .GetCustomHeapProperties(0, D3D12_HEAP_TYPE_UPLOAD)
    };
    println!(
        "CustomHeap(UPLOAD)   : CPUPageProperty={} MemoryPoolPreference={}",
        custom_l1_props.CPUPageProperty.0, custom_l1_props.MemoryPoolPreference.0
    );

    (
        gpu_upload_supported,
        opts12_ok && opts12.EnhancedBarriersSupported.as_bool(),
        opts.ResourceHeapTier.0 as u32,
    )
}

fn probe_single_resource_4096_isolated(props: &D3D12_HEAP_PROPERTIES, label: &str) {
    let (_, _df, adapter, dev) = create_adapter_and_device();
    let bytes = 4096 * MIB;
    let mut info_before = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let _ = unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info_before) };
    let t0 = Instant::now();
    match create_committed_buf(&dev, props, bytes, true, D3D12_RESOURCE_STATE_COMMON) {
        Ok(res) => {
            let create_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let t_map = Instant::now();
            match unsafe { res.Map(0, None, Some(&mut ptr)) } {
                Ok(()) => {
                    let map_ms = t_map.elapsed().as_secs_f64() * 1000.0;
                    unsafe {
                        std::ptr::write_volatile(ptr.cast::<u8>(), 0x11);
                        std::ptr::write_volatile(ptr.cast::<u8>().add(bytes as usize - 1), 0x22);
                        std::arch::x86_64::_mm_sfence();
                    }
                    let mut info_after = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                    let _ = unsafe {
                        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info_after)
                    };
                    let d_local =
                        (info_after.CurrentUsage as i64 - info_before.CurrentUsage as i64) as f64
                            / MIB as f64;
                    println!(
                        "  [4096 MiB] ({label}, isolated) OK | create={create_ms:6.2} ms | map={map_ms:5.2} ms | CPU VA=0x{:016x} | dLOCAL={d_local:+7.1} MiB",
                        ptr as usize
                    );
                    unsafe { res.Unmap(0, None) };
                }
                Err(e) => {
                    println!("  [4096 MiB] ({label}, isolated) Create OK ({create_ms:.2} ms), Map FAILED: {e}");
                }
            }
            drop(res);
        }
        Err(e) => {
            let reason = unsafe { dev.GetDeviceRemovedReason() };
            println!(
                "  [4096 MiB] ({label}, isolated) CreateCommittedResource FAILED: {e} | DeviceRemovedReason={reason:?}"
            );
        }
    }
}

fn probe_rebar_allocation_ceiling(dev: &ProbeDevice, gpu_upload_supported: bool) -> bool {
    println!();
    println!("=========================================================================");
    println!("2. REBAR MAX ALLOCATABLE & MAPPABLE CEILING PROBE (64..4096 MiB + MULTI-HEAP)");
    println!("=========================================================================");

    let safe_single_sizes_mib: [u64; 4] = [64, 256, 1024, 2048];

    let configs: Vec<(&str, D3D12_HEAP_PROPERTIES, bool)> = vec![
        (
            "GPU_UPLOAD (native ReBAR)",
            heap_props_typed(D3D12_HEAP_TYPE_GPU_UPLOAD),
            gpu_upload_supported,
        ),
        (
            "CUSTOM(L1, WRITE_COMBINE)",
            heap_props_custom_l1_wc(),
            true,
        ),
    ];

    let mut custom_l1_works = false;

    for (label, props, try_it) in configs {
        println!("--- Single-Buffer Probe: {label} ---");
        if !try_it {
            println!("  [SKIP] feature flag reports unsupported");
            continue;
        }
        let mut any_ok = false;
        for &mib in &safe_single_sizes_mib {
            let bytes = mib * MIB;
            let local_before = dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_LOCAL).CurrentUsage;
            let nonlocal_before = dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL).CurrentUsage;
            let t0 = Instant::now();
            match create_committed_buf(&dev.device, &props, bytes, true, D3D12_RESOURCE_STATE_COMMON)
            {
                Ok(res) => {
                    any_ok = true;
                    let create_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let t_map = Instant::now();
                    let mut ptr: *mut c_void = std::ptr::null_mut();
                    let map_res = unsafe { res.Map(0, None, Some(&mut ptr)) };
                    let map_ms = t_map.elapsed().as_secs_f64() * 1000.0;
                    match map_res {
                        Ok(()) => {
                            assert!(!ptr.is_null(), "Map returned null");
                            let p = ptr.cast::<u8>();
                            let stride = 4 * MIB as usize;
                            let total = bytes as usize;
                            let mut off = 0usize;
                            while off < total {
                                unsafe { std::ptr::write_volatile(p.add(off), (off >> 22) as u8) };
                                off += stride;
                            }
                            unsafe {
                                std::ptr::write_volatile(p.add(total - 1), 0xA5);
                                std::arch::x86_64::_mm_sfence();
                            }

                            let local_after =
                                dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_LOCAL).CurrentUsage;
                            let nonlocal_after =
                                dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL).CurrentUsage;
                            let d_local =
                                (local_after as i64 - local_before as i64) as f64 / MIB as f64;
                            let d_nonlocal =
                                (nonlocal_after as i64 - nonlocal_before as i64) as f64 / MIB as f64;
                            let gpu_va = unsafe { res.GetGPUVirtualAddress() };
                            println!(
                                "  [{mib:4} MiB] OK | create={create_ms:6.2} ms | map={map_ms:5.2} ms | CPU VA=0x{:016x} | GPU VA=0x{:016x} | dLOCAL={:+7.1} MiB | dNON_LOCAL={:+6.1} MiB",
                                ptr as usize, gpu_va, d_local, d_nonlocal
                            );
                            if label.starts_with("CUSTOM") {
                                custom_l1_works = true;
                            }
                            unsafe { res.Unmap(0, None) };
                        }
                        Err(e) => {
                            println!(
                                "  [{mib:4} MiB] Create OK ({create_ms:.2} ms), Map FAILED: {e}"
                            );
                        }
                    }
                    drop(res);
                }
                Err(e) => {
                    println!("  [{mib:4} MiB] CreateCommittedResource FAILED: {e}");
                    break;
                }
            }
        }
        // Test 4096 MiB single buffer on an isolated throwaway device so a 4 GiB-single-buffer
        // driver rejection / device-removed cannot taint our main probe device!
        if any_ok {
            probe_single_resource_4096_isolated(&props, label);
        }
    }

    // Cumulative multi-allocation probe: prove exact total simultaneously mapped ReBAR ceiling
    // using 1024 MiB chunks up to 6144 MiB (well within 15.5 GiB local VRAM budget).
    if gpu_upload_supported {
        println!("--- Cumulative Simultaneous Mapped GPU_UPLOAD Ceiling (1024 MiB chunks) ---");
        let props = heap_props_typed(D3D12_HEAP_TYPE_GPU_UPLOAD);
        let base_local = dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_LOCAL).CurrentUsage;
        let base_nonlocal = dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL).CurrentUsage;
        let mut live: Vec<(ID3D12Resource, *mut c_void)> = Vec::new();
        for chunk in 1..=6u64 {
            let bytes = 1024 * MIB;
            match create_committed_buf(&dev.device, &props, bytes, true, D3D12_RESOURCE_STATE_COMMON)
            {
                Ok(res) => {
                    let mut ptr: *mut c_void = std::ptr::null_mut();
                    match unsafe { res.Map(0, None, Some(&mut ptr)) } {
                        Ok(()) => {
                            unsafe {
                                std::ptr::write_volatile(ptr.cast::<u8>(), chunk as u8);
                                std::ptr::write_volatile(
                                    ptr.cast::<u8>().add(bytes as usize - 1),
                                    chunk as u8,
                                );
                                std::arch::x86_64::_mm_sfence();
                            }
                            live.push((res, ptr));
                            let cur_local =
                                dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_LOCAL).CurrentUsage;
                            let cur_nonlocal =
                                dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL).CurrentUsage;
                            println!(
                                "  [Total {:4} MiB = {chunk} x 1024 MiB] MAPPED OK | CPU VA=0x{:016x} | dLOCAL={:+7.1} MiB | dNON_LOCAL={:+6.1} MiB",
                                chunk * 1024,
                                ptr as usize,
                                (cur_local as i64 - base_local as i64) as f64 / MIB as f64,
                                (cur_nonlocal as i64 - base_nonlocal as i64) as f64 / MIB as f64,
                            );
                        }
                        Err(e) => {
                            println!("  [Chunk {chunk}] Map FAILED at {} MiB total: {e}", chunk * 1024);
                            drop(res);
                            break;
                        }
                    }
                }
                Err(e) => {
                    println!(
                        "  [Chunk {chunk}] Create FAILED at {} MiB total: {e}",
                        chunk * 1024
                    );
                    break;
                }
            }
        }
        for (res, _) in live {
            unsafe { res.Unmap(0, None) };
            drop(res);
        }
    }

    custom_l1_works
}

fn probe_cpu_bandwidth(dev: &ProbeDevice, gpu_upload_supported: bool, custom_l1_works: bool) {
    println!();
    println!("=========================================================================");
    println!("3. CPU WRITE & CPU READBACK MICRO-BENCHMARKS (RYZEN 5 5600 <-> RX 6800)");
    println!("=========================================================================");

    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    println!("CPU AVX2 detected    : {has_avx2} (using hand-assembled x86_64 inner loops)");

    let write_bytes = 64 * MIB as usize;
    let wc_read_bytes = 4 * MIB as usize;
    let wb_read_bytes = 64 * MIB as usize;

    let mut src_ram = vec![0u8; write_bytes];
    for (i, b) in src_ram.iter_mut().enumerate() {
        *b = (i.wrapping_mul(31) ^ (i >> 7)) as u8;
    }

    let va_ptr = unsafe {
        mem::VirtualAlloc(
            std::ptr::null(),
            write_bytes,
            mem::MEM_COMMIT | mem::MEM_RESERVE,
            mem::PAGE_READWRITE,
        )
    } as *mut u8;
    assert!(!va_ptr.is_null(), "VirtualAlloc failed");
    unsafe { std::ptr::write_bytes(va_ptr, 0x33, write_bytes) };

    let bench_write_read = |name: &str, ptr: *mut u8, is_wc: bool| {
        // Warmup write
        unsafe {
            std::ptr::copy_nonoverlapping(src_ram.as_ptr(), ptr, write_bytes);
            std::arch::x86_64::_mm_sfence();
        }

        let mut memcpy_gbs = [0.0f64; 5];
        for slot in &mut memcpy_gbs {
            let t0 = Instant::now();
            unsafe {
                std::ptr::copy_nonoverlapping(src_ram.as_ptr(), ptr, write_bytes);
                std::arch::x86_64::_mm_sfence();
            }
            let dt = t0.elapsed().as_secs_f64();
            *slot = (write_bytes as f64 / 1e9) / dt;
        }

        let mut avx2_nt_gbs = [0.0f64; 5];
        let mut avx2_st_gbs = [0.0f64; 5];
        if has_avx2 {
            for slot in &mut avx2_nt_gbs {
                let t0 = Instant::now();
                unsafe { avx2_stream_write(ptr, src_ram.as_ptr(), write_bytes) };
                let dt = t0.elapsed().as_secs_f64();
                *slot = (write_bytes as f64 / 1e9) / dt;
            }
            for slot in &mut avx2_st_gbs {
                let t0 = Instant::now();
                unsafe { avx2_store_write(ptr, src_ram.as_ptr(), write_bytes) };
                let dt = t0.elapsed().as_secs_f64();
                *slot = (write_bytes as f64 / 1e9) / dt;
            }
        }

        let rbytes = if is_wc { wc_read_bytes } else { wb_read_bytes };
        let mut scalar_mbs = [0.0f64; 3];
        let mut avx2_rd_mbs = [0.0f64; 3];
        let mut ntdqa_mbs = [0.0f64; 3];
        let mut sink = 0u64;

        for slot in &mut scalar_mbs {
            let t0 = Instant::now();
            sink ^= unsafe { scalar_u64_read(ptr, rbytes) };
            let dt = t0.elapsed().as_secs_f64();
            *slot = (rbytes as f64 / 1e6) / dt;
        }
        if has_avx2 {
            for slot in &mut avx2_rd_mbs {
                let t0 = Instant::now();
                sink ^= unsafe { avx2_regular_read(ptr, rbytes) };
                let dt = t0.elapsed().as_secs_f64();
                *slot = (rbytes as f64 / 1e6) / dt;
            }
            for slot in &mut ntdqa_mbs {
                let t0 = Instant::now();
                sink ^= unsafe { avx2_stream_read_ntdqa(ptr, rbytes) };
                let dt = t0.elapsed().as_secs_f64();
                *slot = (rbytes as f64 / 1e6) / dt;
            }
        }
        std::hint::black_box(sink);

        println!(
            "  {name:<26} | WRITE: memcpy={:5.2} GB/s | avx2_store={:5.2} GB/s | avx2_stream={:5.2} GB/s | READ ({:2} MiB): scalar={:8.1} MB/s | avx2={:8.1} MB/s | ntdqa={:8.1} MB/s",
            median_f64(&mut memcpy_gbs),
            median_f64(&mut avx2_st_gbs),
            median_f64(&mut avx2_nt_gbs),
            rbytes / MIB as usize,
            median_f64(&mut scalar_mbs),
            median_f64(&mut avx2_rd_mbs),
            median_f64(&mut ntdqa_mbs),
        );
    };

    bench_write_read("VirtualAlloc DRAM (WB)", va_ptr, false);
    unsafe { mem::VirtualFree(va_ptr.cast(), 0, mem::MEM_RELEASE) };

    let rb_buf = create_committed_buf(
        &dev.device,
        &heap_props_typed(D3D12_HEAP_TYPE_READBACK),
        write_bytes as u64,
        false,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )
    .expect("READBACK buf");
    let mut rb_ptr: *mut c_void = std::ptr::null_mut();
    unsafe { rb_buf.Map(0, None, Some(&mut rb_ptr)) }.expect("READBACK map");
    bench_write_read("READBACK (L0 Shared WB)", rb_ptr.cast(), false);
    unsafe { rb_buf.Unmap(0, None) };
    drop(rb_buf);

    let up_buf = create_committed_buf(
        &dev.device,
        &heap_props_typed(D3D12_HEAP_TYPE_UPLOAD),
        write_bytes as u64,
        false,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )
    .expect("UPLOAD buf");
    let mut up_ptr: *mut c_void = std::ptr::null_mut();
    unsafe { up_buf.Map(0, None, Some(&mut up_ptr)) }.expect("UPLOAD map");
    bench_write_read("UPLOAD   (L0 Shared WC)", up_ptr.cast(), true);
    unsafe { up_buf.Unmap(0, None) };
    drop(up_buf);

    if gpu_upload_supported {
        let gu_buf = create_committed_buf(
            &dev.device,
            &heap_props_typed(D3D12_HEAP_TYPE_GPU_UPLOAD),
            write_bytes as u64,
            true,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .expect("GPU_UPLOAD buf");
        let mut gu_ptr: *mut c_void = std::ptr::null_mut();
        unsafe { gu_buf.Map(0, None, Some(&mut gu_ptr)) }.expect("GPU_UPLOAD map");
        bench_write_read("GPU_UPLOAD (L1 ReBAR WC)", gu_ptr.cast(), true);
        unsafe { gu_buf.Unmap(0, None) };
        drop(gu_buf);
    }

    if custom_l1_works {
        let cl1_buf = create_committed_buf(
            &dev.device,
            &heap_props_custom_l1_wc(),
            write_bytes as u64,
            true,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .expect("CUSTOM L1 WC buf");
        let mut cl1_ptr: *mut c_void = std::ptr::null_mut();
        unsafe { cl1_buf.Map(0, None, Some(&mut cl1_ptr)) }.expect("CUSTOM L1 map");
        bench_write_read("CUSTOM(L1,WC) ReBAR", cl1_ptr.cast(), true);
        unsafe { cl1_buf.Unmap(0, None) };
        drop(cl1_buf);
    }
}

fn probe_gpu_compute_bandwidth(dev: &mut ProbeDevice, gpu_upload_supported: bool) {
    println!();
    println!("=========================================================================");
    println!("4. GPU COMPUTE SHADER READ BANDWIDTH (64 MiB L3-FIT & 256 MiB DRAM-BOUND)");
    println!("=========================================================================");

    let (rs, pso) = compile_cs_pso(&dev.device, BW_READ_CS_HLSL, s!("cs_bw"));

    let qh_desc = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        Count: 4,
        NodeMask: 0,
    };
    let mut qh: Option<ID3D12QueryHeap> = None;
    unsafe { dev.device.CreateQueryHeap(&qh_desc, &mut qh) }.expect("CreateQueryHeap");
    let query_heap = qh.expect("query_heap");

    let ts_rb = create_committed_buf(
        &dev.device,
        &heap_props_typed(D3D12_HEAP_TYPE_READBACK),
        4096,
        false,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )
    .expect("ts_rb");

    let sink_uav = create_committed_buf(
        &dev.device,
        &heap_props_typed(D3D12_HEAP_TYPE_DEFAULT),
        4096,
        true,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )
    .expect("sink_uav");

    for &size_mib in &[64u64, 256u64] {
        let bytes = size_mib * MIB;
        let num_vec4 = (bytes / 16) as u32;
        let groups = (num_vec4 / (256 * 4)).max(1);
        println!("--- Working Set: {size_mib} MiB ({num_vec4} uint4s, {groups} groups x 256 threads) ---");

        let mut cases: Vec<(&str, ID3D12Resource)> = Vec::new();

        // 1. DEFAULT VRAM (initialized via quick upload copy).
        let default_buf = create_committed_buf(
            &dev.device,
            &heap_props_typed(D3D12_HEAP_TYPE_DEFAULT),
            bytes,
            false,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .expect("DEFAULT buf");
        let seed_up = create_committed_buf(
            &dev.device,
            &heap_props_typed(D3D12_HEAP_TYPE_UPLOAD),
            bytes,
            false,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .expect("seed_up");
        unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            seed_up.Map(0, None, Some(&mut p)).expect("seed map");
            let b = p.cast::<u8>();
            for off in (0..bytes as usize).step_by(4096) {
                std::ptr::write(b.add(off), 0x5A);
            }
            seed_up.Unmap(0, None);
        }
        dev.reset_list();
        unsafe {
            dev.list.CopyBufferRegion(&default_buf, 0, &seed_up, 0, bytes);
            let barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(default_buf.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    }),
                },
            };
            dev.list.ResourceBarrier(&[barrier]);
        }
        dev.submit_and_wait();
        drop(seed_up);
        cases.push(("DEFAULT    (L1 GDDR6 VRAM)", default_buf));

        // 2. GPU_UPLOAD (ReBAR L1 GDDR6 VRAM, persistently mapped!).
        if gpu_upload_supported {
            let gu_buf = create_committed_buf(
                &dev.device,
                &heap_props_typed(D3D12_HEAP_TYPE_GPU_UPLOAD),
                bytes,
                true,
                D3D12_RESOURCE_STATE_COMMON,
            )
            .expect("GPU_UPLOAD bw buf");
            unsafe {
                let mut p: *mut c_void = std::ptr::null_mut();
                gu_buf.Map(0, None, Some(&mut p)).expect("gu map");
                let b = p.cast::<u8>();
                for off in (0..bytes as usize).step_by(4096) {
                    std::ptr::write(b.add(off), 0x7E);
                }
                std::arch::x86_64::_mm_sfence();
            }
            cases.push(("GPU_UPLOAD (L1 ReBAR Mapped)", gu_buf));
        }

        // 3. UPLOAD (L0 Shared RAM over PCIe).
        let up_buf = create_committed_buf(
            &dev.device,
            &heap_props_typed(D3D12_HEAP_TYPE_UPLOAD),
            bytes,
            false,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .expect("UPLOAD bw buf");
        unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            up_buf.Map(0, None, Some(&mut p)).expect("up map");
            let b = p.cast::<u8>();
            for off in (0..bytes as usize).step_by(4096) {
                std::ptr::write(b.add(off), 0x3C);
            }
            std::arch::x86_64::_mm_sfence();
        }
        cases.push(("UPLOAD     (L0 Shared PCIe)", up_buf));

        let sink_va = unsafe { sink_uav.GetGPUVirtualAddress() };

        for (label, buf) in cases {
            let src_va = unsafe { buf.GetGPUVirtualAddress() };
            let params: [u32; 4] = [num_vec4, 1, 0, 0];

            // Warmup: 8 dispatches so RX 6800 boosts clocks out of idle P-state.
            dev.reset_list();
            unsafe {
                dev.list.SetComputeRootSignature(&rs);
                dev.list.SetPipelineState(&pso);
                dev.list
                    .SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                dev.list.SetComputeRootShaderResourceView(1, src_va);
                dev.list.SetComputeRootUnorderedAccessView(2, sink_va);
                for _ in 0..8 {
                    dev.list.Dispatch(groups, 1, 1);
                }
            }
            dev.submit_and_wait();

            let mut gbs_samples = [0.0f64; 7];
            let mut ms_samples = [0.0f64; 7];
            for iter in 0..7 {
                dev.reset_list();
                unsafe {
                    dev.list.SetComputeRootSignature(&rs);
                    dev.list.SetPipelineState(&pso);
                    dev.list
                        .SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                    dev.list.SetComputeRootShaderResourceView(1, src_va);
                    dev.list.SetComputeRootUnorderedAccessView(2, sink_va);
                    dev.list.EndQuery(&query_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    dev.list.Dispatch(groups, 1, 1);
                    dev.list.EndQuery(&query_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    dev.list.ResolveQueryData(
                        &query_heap,
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        0,
                        2,
                        &ts_rb,
                        0,
                    );
                }
                dev.submit_and_wait();

                let mut ts_ptr: *mut c_void = std::ptr::null_mut();
                let ticks = unsafe {
                    ts_rb.Map(0, None, Some(&mut ts_ptr)).expect("ts_rb map");
                    let arr = std::slice::from_raw_parts(ts_ptr.cast::<u64>(), 2);
                    let delta = arr[1].saturating_sub(arr[0]);
                    ts_rb.Unmap(0, None);
                    delta
                };
                let secs = ticks as f64 / dev.timestamp_freq as f64;
                ms_samples[iter] = secs * 1000.0;
                gbs_samples[iter] = (bytes as f64 / 1e9) / secs;
            }

            let med_ms = median_f64(&mut ms_samples);
            let med_gbs = median_f64(&mut gbs_samples);
            let max_gbs = gbs_samples.iter().copied().fold(0.0f64, f64::max);
            println!(
                "  {label:<28} | median = {med_ms:6.3} ms ({med_gbs:7.2} GB/s) | peak = {max_gbs:7.2} GB/s"
            );
            drop(buf);
        }
    }
}

fn probe_zero_copy_coherency(dev: &mut ProbeDevice, gpu_upload_supported: bool) {
    println!();
    println!("=========================================================================");
    println!("5. ZERO-COPY CPU WRITE -> GPU READ & GPU UAV WRITE -> CPU READ COHERENCY");
    println!("=========================================================================");

    if !gpu_upload_supported {
        println!("  [SKIP] GPU_UPLOAD unsupported");
        return;
    }

    let (rs, pso) = compile_cs_pso(&dev.device, COHERENCY_CS_HLSL, s!("cs_coherency"));

    let bytes = 4 * MIB;
    let num_dwords = (bytes / 4) as u32;
    let groups = num_dwords.div_ceil(256);

    let gu_buf = create_committed_buf(
        &dev.device,
        &heap_props_typed(D3D12_HEAP_TYPE_GPU_UPLOAD),
        bytes,
        true,
        D3D12_RESOURCE_STATE_COMMON,
    )
    .expect("coherency GPU_UPLOAD buf");

    let mut gu_ptr: *mut c_void = std::ptr::null_mut();
    unsafe { gu_buf.Map(0, None, Some(&mut gu_ptr)) }.expect("coherency Map");
    let gu_va = unsafe { gu_buf.GetGPUVirtualAddress() };

    let res_uav = create_committed_buf(
        &dev.device,
        &heap_props_typed(D3D12_HEAP_TYPE_DEFAULT),
        256,
        true,
        D3D12_RESOURCE_STATE_COMMON,
    )
    .expect("res_uav");
    let res_zero = create_committed_buf(
        &dev.device,
        &heap_props_typed(D3D12_HEAP_TYPE_UPLOAD),
        256,
        false,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )
    .expect("res_zero");
    let res_rb = create_committed_buf(
        &dev.device,
        &heap_props_typed(D3D12_HEAP_TYPE_READBACK),
        256,
        false,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )
    .expect("res_rb");

    unsafe {
        let mut z: *mut c_void = std::ptr::null_mut();
        res_zero.Map(0, None, Some(&mut z)).expect("zero map");
        std::ptr::write_bytes(z.cast::<u8>(), 0, 256);
        res_zero.Unmap(0, None);
    }

    for round in 1u32..=5 {
        let seed = round.wrapping_mul(0x9E37_79B9);
        let mut expected_xor = 0u32;
        let slice =
            unsafe { std::slice::from_raw_parts_mut(gu_ptr.cast::<u32>(), num_dwords as usize) };
        for (i, slot) in slice.iter_mut().enumerate() {
            let v = seed ^ (i as u32).wrapping_mul(0x85EB_CA6B);
            *slot = v;
            if (i & 255) == 0 {
                expected_xor ^= v;
            }
        }
        unsafe { std::arch::x86_64::_mm_sfence() };

        let params: [u32; 4] = [num_dwords, seed, 0, 0];
        dev.reset_list();
        unsafe {
            dev.list.CopyBufferRegion(&res_uav, 0, &res_zero, 0, 16);
            let b1 = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(res_uav.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            };
            dev.list.ResourceBarrier(&[b1]);

            dev.list.SetComputeRootSignature(&rs);
            dev.list.SetPipelineState(&pso);
            dev.list
                .SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            dev.list.SetComputeRootShaderResourceView(1, gu_va);
            dev.list
                .SetComputeRootUnorderedAccessView(2, res_uav.GetGPUVirtualAddress());
            dev.list.Dispatch(groups, 1, 1);

            let b2 = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(res_uav.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            dev.list.ResourceBarrier(&[b2]);
            dev.list.CopyBufferRegion(&res_rb, 0, &res_uav, 0, 16);
            let b3 = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(res_uav.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                    }),
                },
            };
            dev.list.ResourceBarrier(&[b3]);
        }
        dev.submit_and_wait();

        let (mismatches, got_xor) = unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            res_rb.Map(0, None, Some(&mut p)).expect("rb map");
            let vals = std::slice::from_raw_parts(p.cast::<u32>(), 2);
            let pair = (vals[0], vals[1]);
            res_rb.Unmap(0, None);
            pair
        };
        println!(
            "  [CPU->GPU Round {round}] seed=0x{seed:08x} | 4 MiB ({num_dwords} dwords) | mismatches={mismatches} | xor=0x{got_xor:08x} (expected 0x{expected_xor:08x}) -> {}",
            if mismatches == 0 && got_xor == expected_xor {
                "PASS"
            } else {
                "FAIL"
            }
        );
        assert_eq!(mismatches, 0, "Zero-copy CPU->GPU coherency mismatch!");
        assert_eq!(got_xor, expected_xor, "Zero-copy CPU->GPU XOR mismatch!");
    }

    // GPU UAV write -> CPU direct readback coherency on the SAME persistently mapped GPU_UPLOAD buffer.
    let gpu_seed = 0xCAFE_BABEu32;
    let check_dwords = 65_536u32;
    let params_w: [u32; 4] = [check_dwords, gpu_seed, 1, 0];
    dev.reset_list();
    unsafe {
        dev.list.SetComputeRootSignature(&rs);
        dev.list.SetPipelineState(&pso);
        dev.list
            .SetComputeRoot32BitConstants(0, 4, params_w.as_ptr().cast(), 0);
        dev.list.SetComputeRootShaderResourceView(1, gu_va);
        dev.list.SetComputeRootUnorderedAccessView(2, gu_va);
        dev.list.Dispatch(check_dwords.div_ceil(256), 1, 1);
    }
    dev.submit_and_wait();

    let mut gpu_to_cpu_mismatches = 0u32;
    let slice = unsafe { std::slice::from_raw_parts(gu_ptr.cast::<u32>(), check_dwords as usize) };
    for (i, &got) in slice.iter().enumerate() {
        let exp = gpu_seed ^ (i as u32).wrapping_mul(0x27D4_EB2D);
        if got != exp {
            gpu_to_cpu_mismatches += 1;
        }
    }
    println!(
        "  [GPU UAV->CPU]   seed=0x{gpu_seed:08x} | 256 KiB ({check_dwords} dwords) | mismatches={gpu_to_cpu_mismatches} -> {}",
        if gpu_to_cpu_mismatches == 0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    assert_eq!(
        gpu_to_cpu_mismatches, 0,
        "GPU UAV->CPU coherency mismatch on GPU_UPLOAD!"
    );

    unsafe { gu_buf.Unmap(0, None) };
}

fn probe_placed_heap_and_va_compat(
    dev: &mut ProbeDevice,
    gpu_upload_supported: bool,
    enhanced_barriers: bool,
    heap_tier: u32,
) {
    println!();
    println!("=========================================================================");
    println!("6. CreateHeap(GPU_UPLOAD) + CreatePlacedResource + VA / VirtualQuery PROBE");
    println!("=========================================================================");

    if gpu_upload_supported {
        for &heap_mib in &[1024u64, 2048u64] {
            let heap_bytes = heap_mib * MIB;
            let flags = if heap_tier >= 2 {
                D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES
            } else {
                D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS
            };
            let hdesc = D3D12_HEAP_DESC {
                SizeInBytes: heap_bytes,
                Properties: heap_props_typed(D3D12_HEAP_TYPE_GPU_UPLOAD),
                Alignment: 0,
                Flags: flags,
            };
            let local_before = dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_LOCAL).CurrentUsage;
            let t0 = Instant::now();
            let mut raw_heap: Option<ID3D12Heap> = None;
            let res = unsafe { dev.device.CreateHeap(&hdesc, &mut raw_heap) };
            let heap_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match res {
                Ok(()) => {
                    let heap = raw_heap.expect("CreateHeap returned None");
                    let local_after = dev.query_mem(DXGI_MEMORY_SEGMENT_GROUP_LOCAL).CurrentUsage;
                    let d_local = (local_after as i64 - local_before as i64) as f64 / MIB as f64;
                    println!(
                        "  CreateHeap(GPU_UPLOAD, {heap_mib} MiB, flags=0x{:x}): OK in {heap_ms:.2} ms | dLOCAL={d_local:+.1} MiB",
                        flags.0
                    );

                    if heap_mib == 1024 {
                        let whole_desc = buffer_desc(heap_bytes, true);
                        let mut whole_buf: Option<ID3D12Resource> = None;
                        let whole_ok = unsafe {
                            dev.device.CreatePlacedResource(
                                &heap,
                                0,
                                &whole_desc,
                                D3D12_RESOURCE_STATE_COMMON,
                                None,
                                &mut whole_buf,
                            )
                        };
                        let mut whole_va = 0usize;
                        let mut whole_gpu_va = 0u64;
                        if let Ok(()) = whole_ok {
                            let wb = whole_buf.as_ref().unwrap();
                            let mut p: *mut c_void = std::ptr::null_mut();
                            unsafe { wb.Map(0, None, Some(&mut p)) }.expect("whole_buf Map");
                            whole_va = p as usize;
                            whole_gpu_va = unsafe { wb.GetGPUVirtualAddress() };
                            println!(
                                "  Whole-heap PlacedResource(1024 MiB): OK | CPU VA=0x{whole_va:016x} (<4GiB? {}) | GPU VA=0x{whole_gpu_va:016x}",
                                whole_va < (1usize << 32)
                            );

                            let mut mbi = mem::MEMORY_BASIC_INFORMATION::default();
                            let vq = unsafe {
                                mem::VirtualQuery(
                                    p,
                                    &mut mbi,
                                    size_of::<mem::MEMORY_BASIC_INFORMATION>(),
                                )
                            };
                            if vq != 0 {
                                println!(
                                    "  VirtualQuery(GPU_UPLOAD VA): Base=0x{:016x} AllocBase=0x{:016x} RegionSize={:.1} MiB Type={} Protect={} AllocProtect={}",
                                    mbi.BaseAddress as usize,
                                    mbi.AllocationBase as usize,
                                    fmt_mib(mbi.RegionSize as u64),
                                    fmt_mem_type(mbi.Type),
                                    fmt_protect(mbi.Protect),
                                    fmt_protect(mbi.AllocationProtect),
                                );
                            }

                            let mut old_prot = 0u32;
                            let vp_ro = unsafe {
                                mem::VirtualProtect(
                                    p,
                                    64 * KIB as usize,
                                    mem::PAGE_READONLY,
                                    &mut old_prot,
                                )
                            };
                            if vp_ro != 0 {
                                unsafe {
                                    let mut tmp = 0u32;
                                    mem::VirtualProtect(p, 64 * KIB as usize, old_prot, &mut tmp);
                                }
                                println!(
                                    "  VirtualProtect(GPU_UPLOAD VA, READONLY): SUCCEEDED (restored old=0x{old_prot:x})"
                                );
                            } else {
                                let gle =
                                    unsafe { windows_sys::Win32::Foundation::GetLastError() };
                                println!(
                                    "  VirtualProtect(GPU_UPLOAD VA, READONLY): REFUSED (GetLastError={gle})"
                                );
                            }

                            if let Ok(dev13) = dev.device.cast::<ID3D12Device13>() {
                                let test_va = unsafe {
                                    mem::VirtualAlloc(
                                        std::ptr::null(),
                                        64 * KIB as usize,
                                        mem::MEM_COMMIT | mem::MEM_RESERVE,
                                        mem::PAGE_READWRITE,
                                    )
                                };
                                if !test_va.is_null() {
                                    let open_res: windows::core::Result<ID3D12Heap> = unsafe {
                                        dev13.OpenExistingHeapFromAddress1(
                                            test_va,
                                            64 * KIB as usize,
                                        )
                                    };
                                    match open_res {
                                        Ok(h) => {
                                            let hd = unsafe { h.GetDesc() };
                                            println!(
                                                "  OpenExistingHeapFromAddress1(VirtualAlloc 64 KiB): OK | Type={} CPUPageProp={} PoolPref={} (L0=1, L1=2)",
                                                hd.Properties.Type.0,
                                                hd.Properties.CPUPageProperty.0,
                                                hd.Properties.MemoryPoolPreference.0
                                            );
                                            drop(h);
                                        }
                                        Err(e) => {
                                            println!(
                                                "  OpenExistingHeapFromAddress1(VirtualAlloc 64 KiB): FAILED ({e})"
                                            );
                                        }
                                    }
                                    unsafe {
                                        mem::VirtualFree(test_va, 0, mem::MEM_RELEASE);
                                    }
                                }
                            }
                        }

                        let sub_specs: [(u64, u64); 16] = [
                            (0, 64 * KIB),
                            (64 * KIB, 64 * KIB),
                            (128 * KIB, 256 * KIB),
                            (512 * KIB, 512 * KIB),
                            (1 * MIB, 1 * MIB),
                            (2 * MIB, 2 * MIB),
                            (4 * MIB, 4 * MIB),
                            (8 * MIB, 8 * MIB),
                            (16 * MIB, 16 * MIB),
                            (32 * MIB, 32 * MIB),
                            (64 * MIB, 64 * MIB),
                            (128 * MIB, 64 * MIB),
                            (256 * MIB, 64 * MIB),
                            (384 * MIB, 64 * MIB),
                            (512 * MIB, 128 * MIB),
                            (768 * MIB, 128 * MIB),
                        ];
                        let mut placed_list: Vec<(ID3D12Resource, usize, u64, u64)> =
                            Vec::with_capacity(sub_specs.len());
                        let t_place = Instant::now();
                        for &(off, sz) in &sub_specs {
                            let d = buffer_desc(sz, true);
                            let mut b: Option<ID3D12Resource> = None;
                            unsafe {
                                dev.device
                                    .CreatePlacedResource(
                                        &heap,
                                        off,
                                        &d,
                                        D3D12_RESOURCE_STATE_COMMON,
                                        None,
                                        &mut b,
                                    )
                                    .expect("CreatePlacedResource sub-buffer");
                            }
                            let buf = b.unwrap();
                            let mut p: *mut c_void = std::ptr::null_mut();
                            unsafe { buf.Map(0, None, Some(&mut p)) }.expect("sub Map");
                            let gva = unsafe { buf.GetGPUVirtualAddress() };
                            placed_list.push((buf, p as usize, gva, off));
                        }
                        let avg_place_us =
                            t_place.elapsed().as_secs_f64() * 1e6 / sub_specs.len() as f64;

                        let mut commit_list = Vec::with_capacity(16);
                        let t_commit = Instant::now();
                        for _ in 0..16 {
                            let b = create_committed_buf(
                                &dev.device,
                                &heap_props_typed(D3D12_HEAP_TYPE_GPU_UPLOAD),
                                MIB,
                                true,
                                D3D12_RESOURCE_STATE_COMMON,
                            )
                            .expect("committed 1 MiB");
                            let mut p: *mut c_void = std::ptr::null_mut();
                            unsafe { b.Map(0, None, Some(&mut p)) }.expect("committed Map");
                            commit_list.push(b);
                        }
                        let avg_commit_us = t_commit.elapsed().as_secs_f64() * 1e6 / 16.0;
                        for b in &commit_list {
                            unsafe { b.Unmap(0, None) };
                        }
                        drop(commit_list);

                        let cpu_va_exact_offset = placed_list
                            .iter()
                            .all(|&(_, va, _, off)| whole_va != 0 && va == whole_va + off as usize);
                        let gpu_va_exact_offset = placed_list
                            .iter()
                            .all(|&(_, _, gva, off)| whole_gpu_va != 0 && gva == whole_gpu_va + off);

                        let sub4_ptr = placed_list[4].1 as *mut u32;
                        let whole_at_1m = (whole_va + MIB as usize) as *const u32;
                        unsafe {
                            std::ptr::write_volatile(sub4_ptr, 0x1337_C0DE);
                            std::arch::x86_64::_mm_sfence();
                        }
                        let read_via_whole = unsafe { std::ptr::read_volatile(whole_at_1m) };

                        println!(
                            "  16 Placed sub-buffers: avg={avg_place_us:6.1} us/buf vs Committed(1 MiB) avg={avg_commit_us:6.1} us/buf ({:.1}x faster)",
                            avg_commit_us / avg_place_us.max(0.1)
                        );
                        println!(
                            "  Placed VA contiguity : CPU_VA==(whole+off)={cpu_va_exact_offset} | GPU_VA==(whole+off)={gpu_va_exact_offset} | alias_visible={} (got 0x{read_via_whole:08x})",
                            read_via_whole == 0x1337_C0DE
                        );
                        if !cpu_va_exact_offset {
                            for (i, &(_, va, gva, off)) in placed_list.iter().take(4).enumerate() {
                                println!(
                                    "    sub[{i}] off=0x{off:08x} CPU_VA=0x{va:016x} (delta={:+}) GPU_VA=0x{gva:016x} (delta={:+})",
                                    va as isize - whole_va as isize,
                                    gva as i64 - whole_gpu_va as i64
                                );
                            }
                        }

                        for (b, _, _, _) in placed_list {
                            unsafe { b.Unmap(0, None) };
                        }
                        if let Some(wb) = whole_buf {
                            unsafe { wb.Unmap(0, None) };
                        }
                    }
                    drop(heap);
                }
                Err(e) => {
                    println!(
                        "  CreateHeap(GPU_UPLOAD, {heap_mib} MiB, flags=0x{:x}): FAILED: {e}",
                        flags.0
                    );
                }
            }
        }
    }

    // Direct Pool-2 5/4-scaled DEFAULT ID3D12Heap aliasing smoke test on RX 6800:
    // Series S Pool 2 physical section = 297 MiB -> 5/4 scaled = 372 MiB (64 KiB aligned).
    println!();
    println!("=========================================================================");
    println!("7. DIRECT POOL-2 5/4-SCALED DEFAULT HEAP ALIASING PROBE (372 MiB, TIER {heap_tier})");
    println!("=========================================================================");
    let pool2_heap_bytes: u64 = 372 * MIB;
    let pool2_flags = if heap_tier >= 2 {
        D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES
    } else {
        D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES
    };
    let p2_desc = D3D12_HEAP_DESC {
        SizeInBytes: pool2_heap_bytes,
        Properties: heap_props_typed(D3D12_HEAP_TYPE_DEFAULT),
        Alignment: 0,
        Flags: pool2_flags,
    };
    let t_p2 = Instant::now();
    let mut p2_heap_opt: Option<ID3D12Heap> = None;
    unsafe { dev.device.CreateHeap(&p2_desc, &mut p2_heap_opt) }.expect("Pool 2 CreateHeap");
    let p2_heap = p2_heap_opt.expect("p2_heap");
    let p2_ms = t_p2.elapsed().as_secs_f64() * 1000.0;

    let rt_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 1920,
        Height: 1080,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    let uav_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 1920,
        Height: 1080,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let ds_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 1920,
        Height: 1080,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_D32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    };

    let rt_ai = unsafe { dev.device.GetResourceAllocationInfo(0, &[rt_desc]) };
    let uav_ai = unsafe { dev.device.GetResourceAllocationInfo(0, &[uav_desc]) };
    let ds_ai = unsafe { dev.device.GetResourceAllocationInfo(0, &[ds_desc]) };

    let t_place_tex = Instant::now();
    let mut rt_res: Option<ID3D12Resource> = None;
    let mut uav_res: Option<ID3D12Resource> = None;
    let mut ds_res: Option<ID3D12Resource> = None;
    unsafe {
        dev.device
            .CreatePlacedResource(
                &p2_heap,
                0,
                &rt_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut rt_res,
            )
            .expect("place RT");
        dev.device
            .CreatePlacedResource(
                &p2_heap,
                0,
                &uav_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut uav_res,
            )
            .expect("place aliased UAV at offset 0");
        dev.device
            .CreatePlacedResource(
                &p2_heap,
                0,
                &ds_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut ds_res,
            )
            .expect("place aliased DS at offset 0");
    }
    let place_tex_us = t_place_tex.elapsed().as_secs_f64() * 1e6 / 3.0;
    let rt_res = rt_res.unwrap();
    let uav_res = uav_res.unwrap();
    let ds_res = ds_res.unwrap();

    if enhanced_barriers {
        dev.reset_list();
        let make_discard = |r: &ID3D12Resource,
                            sync_after: D3D12_BARRIER_SYNC,
                            access_after: D3D12_BARRIER_ACCESS,
                            layout_after: D3D12_BARRIER_LAYOUT| {
            D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: sync_after,
                AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
                AccessAfter: access_after,
                LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
                LayoutAfter: layout_after,
                pResource: ManuallyDrop::new(Some(r.clone())),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    NumMipLevels: 0,
                    FirstArraySlice: 0,
                    NumArraySlices: 0,
                    FirstPlane: 0,
                    NumPlanes: 0,
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            }
        };
        let b_rt = make_discard(
            &rt_res,
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        );
        let b_uav = make_discard(
            &uav_res,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        );
        let b_ds = make_discard(
            &ds_res,
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        );
        for b in [b_rt, b_uav, b_ds] {
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pTextureBarriers: &b,
                },
            };
            unsafe { dev.list.Barrier(&[group]) };
            let _ = ManuallyDrop::into_inner(b.pResource);
        }
        dev.submit_and_wait();
    }

    println!(
        "  Pool-2 372 MiB DEFAULT Heap: created in {p2_ms:.2} ms | placed RT({:.1} MiB) + UAV({:.1} MiB) + DS({:.1} MiB) aliased at offset 0 (avg {place_tex_us:.1} us/tex) | EnhancedBarrier(DISCARD)={enhanced_barriers} -> PASS",
        fmt_mib(rt_ai.SizeInBytes),
        fmt_mib(uav_ai.SizeInBytes),
        fmt_mib(ds_ai.SizeInBytes)
    );

    drop(ds_res);
    drop(uav_res);
    drop(rt_res);
    drop(p2_heap);
}

#[test]
fn leap3_live_rx6800_rebar_hardware_probe() {
    let mut dev = ProbeDevice::new();
    let (gpu_upload_supported, enhanced_barriers, heap_tier) = probe_capabilities(&dev);
    let custom_l1_works = probe_rebar_allocation_ceiling(&dev, gpu_upload_supported);
    probe_cpu_bandwidth(&dev, gpu_upload_supported, custom_l1_works);
    probe_gpu_compute_bandwidth(&mut dev, gpu_upload_supported);
    probe_zero_copy_coherency(&mut dev, gpu_upload_supported);
    probe_placed_heap_and_va_compat(&mut dev, gpu_upload_supported, enhanced_barriers, heap_tier);

    let reason = unsafe { dev.device.GetDeviceRemovedReason() };
    assert!(
        reason.is_ok(),
        "D3D12 device was removed during probe: {reason:?}"
    );
    println!();
    println!("ALL PROBES COMPLETED CLEANLY (GetDeviceRemovedReason = S_OK).");
}
