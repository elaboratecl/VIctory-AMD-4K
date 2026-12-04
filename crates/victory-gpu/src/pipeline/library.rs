//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Every host pipeline goes into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter or driver, and
//!    an entry whose description differs, so neither is ever used.
//! 2. The title pipelines a run drew or dispatched with are listed by a key
//!    known when the title creates them (their shader containers and
//!    graphics state); the next run hands those to the workers at
//!    creation, during loading.
//!
//! Library calls overlap: the host documents the library as safe to use
//! from several threads ("The pipeline library is thread-safe to use, and
//! will internally synchronize as necessary", `CreatePipelineLibrary`,
//! Thread Safety), with one exception kept here: two loads of the same
//! pipeline are made one after the other ([`same_name`]). Under one lock of
//! ours for every call, the eight workers made pipelines one at a time:
//! 87 to 96 of 110 looks at each worker found it waiting for that lock
//! (run 49), and an earlier run's 2,300 pipelines, all in the library, were
//! still being loaded 46 s into the opening cutscene.
//! `VICTORY_LIBRARY_LOCK=1`: one call at a time, as before.
//!
//! The library's file is mapped, not read into memory ([`Blob`]): the host
//! keeps pointing into the bytes it was made from for as long as it lives,
//! and read into a buffer they were 1,352 MB of the process's own memory
//! for the whole run (run 60), all of it in physical memory. Mapped, the
//! pages are the file's: only those the host reads are in memory, and the
//! system can drop them without writing them anywhere. A save writes the
//! new library through a mapping of the new file in the same way (a buffer
//! of the library's size was made, filled and written out at each save).
//! `VICTORY_LIBRARY_MAP=0`: read and written through buffers, as before.
//!
//! The mapped file's handle stays open for as long as the mapping lives
//! ([`holds`]). A save renames the new library over the file this run has
//! mapped, and with the handle closed Windows then gives up the old file's
//! contents: every page of the mapping that is not in memory at that
//! moment, or leaves memory later (the trim below, or Windows taking pages
//! back), reads as zeros from then on. The host's library reads such pages
//! as stored pipelines; the driver, handed a pipeline of zeros, removes the
//! device with DXGI_ERROR_DRIVER_INTERNAL_ERROR (runs 72, 73 and 82, each
//! within 5 ms of the first library call after a save and a trim; and the
//! library run 77 saved from such pages was refused by run 78). Measured
//! with a 64 MB file written past the system's cache, mapped and replaced:
//! 16,352 of 16,384 pages read zeros with the handle closed, none with it
//! open (the test below). `VICTORY_LIBRARY_HANDLE=0`: closed, as before.
//!
//! A save holds the mutable delta library alone while it asks the size of and
//! writes it out: keeping the existing `host-pipelines.bin` (1.3 to 1.7 GB) as
//! an immutable read-only base shard and storing newly compiled pipelines into
//! a small mutable delta shard (`shards/delta-NNNN.plib`, <= 64 MB by default,
//! rolled over once full) eliminates 1.5 GB rewrites during gameplay. Combined
//! with `VICTORY_STORE_LATER=1` (now ON by default; rollback
//! `VICTORY_STORE_LATER=0` or `VICTORY_LIBRARY_STORE_LATER=0`) and offloading
//! periodic saves to a dedicated low-priority background thread
//! (`victory-library-save`) with synchronous flush on shutdown, runtime PSO
//! compilation never stalls behind disk serialization.
//! `VICTORY_LIBRARY_SHARDS=0` reverts to monolithic saves;
//! `VICTORY_LIBRARY=0` keeps no library at all ([`library`]);
//! `VICTORY_LIBRARY_SAVE_S` sets how often a save may come ([`save_every`]).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    if DIR.set(dir).is_err() && warm_shard_name().is_some() {
        // Isolated `victory warm` worker processes call `use_shader_cache`
        // once at startup and once at batch end to flush their standalone
        // per-chunk `.plib` shard without modifying `victory-hle`.
        save(true);
    }
}

/// The folder the library is kept in.
pub(super) fn folder() -> Option<PathBuf> {
    DIR.get().cloned()
}

/// Host pipelines created, loaded from the library, and title pipelines
/// started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);
/// For the memory lines: the bytes of the library's file, kept in memory
/// while the library lives, and the bytes the last save wrote (a buffer of
/// that size is made, filled and written every time pipelines were added,
/// at most every [`save_every`]).
pub(crate) static BLOB: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);

/// Whether the library's file is mapped ([`Blob`]) and saved through a
/// mapping. On by default; `VICTORY_LIBRARY_MAP=0` uses buffers, as before.
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// Whether the mapped library file's handle is kept open while it is
/// mapped (see the module's notes: without it a save in the same run turns
/// the mapping's pages into zeros as they leave memory). On by default;
/// `VICTORY_LIBRARY_HANDLE=0` closes it after mapping, as before.
fn holds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_HANDLE").is_none_or(|v| v != "0"))
}

/// A whole file mapped into memory: read-only (the library's file) or
/// writable (the file a save fills). Unmapped when dropped.
struct Mapped {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// The file, for a mapping made by [`Mapped::open`] ([`holds`]): open
    /// until after the view is unmapped, so that the file a rename took
    /// the name from keeps its contents for the view.
    _file: Option<std::fs::File>,
}

impl Mapped {
    /// Maps `file` (`len` bytes, not zero) for reading, or for reading and
    /// writing.
    fn map(file: &std::fs::File, len: usize, write: bool) -> Option<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE,
        };
        if len == 0 {
            return None;
        }
        // SAFETY: a file we hold open; the view keeps the file's pages
        // after the mapping object and the file are closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                if write { PAGE_READWRITE } else { PAGE_READONLY },
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, if write { FILE_MAP_WRITE } else { FILE_MAP_READ }, 0, 0, 0);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Mapped { at, len, _file: None })
    }

    /// The file at `path`, mapped for reading; `None` if it is not there,
    /// is empty or cannot be mapped.
    fn open(path: &std::path::Path) -> Option<Mapped> {
        Mapped::open_holding(path, holds())
    }

    /// As [`Mapped::open`]; `hold` says whether the file stays open with
    /// the mapping.
    fn open_holding(path: &std::path::Path, hold: bool) -> Option<Mapped> {
        // Opened as the standard library opens a file to read: others may
        // read, write, rename and delete it meanwhile, so a save still
        // renames the new library over this one.
        let file = std::fs::File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        let mut mapped = Mapped::map(&file, len, false)?;
        if hold {
            mapped._file = Some(file);
        }
        Some(mapped)
    }

    /// A new file of `len` bytes at `path` (replacing what is there),
    /// mapped for writing.
    fn create(path: &std::path::Path, len: usize) -> Option<Mapped> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .ok()?;
        file.set_len(len as u64).ok()?;
        Mapped::map(&file, len, true)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the view holds `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast(), self.len) }
    }

    /// Only for a view made by [`Mapped::create`].
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our view.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
enum Blob {
    /// No file (an empty library).
    None,
    /// The file read into memory (`VICTORY_LIBRARY_MAP=0`, tests, or a file
    /// that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped.
    Mapped(Mapped),
}

impl Blob {
    /// The file at `path`: a sibling `.next` file left by an earlier save
    /// takes its place first.
    fn of_path(path: &Path) -> Blob {
        promote_next_file(path);
        if mapped()
            && let Some(file) = Mapped::open(path)
        {
            return Blob::Mapped(file);
        }
        match std::fs::read(path) {
            Ok(bytes) if !bytes.is_empty() => Blob::Held(bytes),
            _ => Blob::None,
        }
    }

    /// The legacy monolithic library file in `dir` (`host-pipelines.bin`).
    #[cfg(test)]
    fn of(dir: &Path) -> Blob {
        Blob::of_path(&dir.join(LIBRARY_FILE))
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Blob::None => &[],
            Blob::Held(bytes) => bytes,
            Blob::Mapped(file) => file.bytes(),
        }
    }
}

/// All mapped library/shard views `(address, bytes)` belonging to the process-wide
/// `LIBRARY`, when a pipeline was last loaded (`crate::host::now_ms`), and whether
/// their pages were let go since ([`trim`]).
static MAPPED_VIEWS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static HAS_MAPPED: AtomicBool = AtomicBool::new(false);
static LOADED_AT: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicBool = AtomicBool::new(false);
/// The bytes of mapped views let go so far, for the memory line.
pub(crate) static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
/// When mapped pages were last let go (`crate::host::now_ms`), and how
/// often and when a save of this run last renamed a new library over a
/// mapped file: for [`removal_note`].
static TRIMMED_AT: AtomicU64 = AtomicU64::new(0);
static REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn register_mapped_view(blob: &Blob) {
    if let Blob::Mapped(file) = blob {
        MAPPED_VIEWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((file.at.Value as usize, file.len));
        HAS_MAPPED.store(true, Ordering::Release);
    }
}

/// The library calls running now: thread, what (load, make, store,
/// serialise), the pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// A library call of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the library calls
/// running at that moment, whether this run replaced the mapped file and
/// let its pages go, and how many pages of the mapping read as zeros now.
/// A library holds no page of zeros (the 259 MB one of run 83 has no run of
/// 2,048 zero bytes): each such page is one whose contents were lost (see
/// the module's notes), and a pipeline stored there is what the driver was
/// handed.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipeline library: ");
    {
        let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if calls.is_empty() {
            text.push_str("no call running");
        }
        for (i, (thread, what, name, since)) in calls.iter().enumerate() {
            let _ = write!(
                text,
                "{}{what} of {name} running for {:.1} ms on thread {thread}",
                if i == 0 { "" } else { ", " },
                now.saturating_sub(*since) as f64 / 1000.0
            );
        }
    }
    let views = MAPPED_VIEWS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if views.is_empty() {
        text.push_str("; its file is not mapped");
        return text;
    }
    let total_len: usize = views.iter().map(|&(_, len)| len).sum();
    let ago = |ms: u64| crate::host::now_ms().saturating_sub(ms) as f64 / 1000.0;
    let _ = write!(
        text,
        "; its file is mapped ({total_len} bytes across {} views), the handle {}",
        views.len(),
        if holds() { "kept open" } else { "closed (VICTORY_LIBRARY_HANDLE=0)" }
    );
    match REPLACED[0].load(Ordering::Relaxed) {
        0 => text.push_str("; this run has not replaced the file"),
        n => {
            let _ = write!(
                text,
                "; this run replaced the file under the mapping {n} times, last {:.1} s ago",
                ago(REPLACED[1].load(Ordering::Relaxed))
            );
        }
    }
    if TRIMMED_BYTES.load(Ordering::Relaxed) > 0 {
        let _ = write!(text, "; its pages were last let go {:.1} s ago", ago(TRIMMED_AT.load(Ordering::Relaxed)));
    }
    // Within two seconds: pages not in memory come from the disk.
    let started = std::time::Instant::now();
    let (mut zero, mut looked, mut first) = (0u64, 0u64, None);
    'views: for &(at, len) in &views {
        // SAFETY: each view lives as long as `LIBRARY`, which is never dropped.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        for (n, page) in bytes.chunks(4096).enumerate() {
            if n % 4096 == 0 && started.elapsed() > std::time::Duration::from_secs(2) {
                break 'views;
            }
            looked += 1;
            if page.iter().all(|&b| b == 0) {
                zero += 1;
                if first.is_none() {
                    first = Some(looked - 1);
                }
            }
        }
    }
    let _ = write!(text, "; {zero} of the {looked} pages looked at read as zeros now");
    if let Some(first) = first {
        let _ = write!(text, " (the first is page {first}): the library's contents were lost there");
    }
    text
}

/// Lets the mapped library file's pages go from the process's memory once
/// no pipeline has been loaded for ten seconds. The host reads nearly the
/// whole file while the early pipelines load (run 65: all 1,490 MB of it
/// were in the process's memory a minute in, and 1,300 MB still at the
/// end, on a PC with 2 GB free); after that it reads the file again only
/// when a new pipeline loads. Pages let go stay in Windows' file cache
/// while nothing else wants the memory, and come back on the next read.
/// Called once a second by the sweep; does its work on a thread of its own
/// (hundreds of thousands of pages), once after each burst of loads.
/// `VICTORY_LIBRARY_TRIM=0`: the pages stay until Windows takes them.
pub(crate) fn trim() {
    static ON: OnceLock<bool> = OnceLock::new();
    if !HAS_MAPPED.load(Ordering::Acquire)
        || TRIMMED.load(Ordering::Relaxed)
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_TRIM").is_none_or(|v| v != "0"))
    {
        return;
    }
    let quiet_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    if crate::host::now_ms() < LOADED_AT.load(Ordering::Relaxed) + quiet_ms
        || TRIMMED.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let views = MAPPED_VIEWS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if views.is_empty() {
        TRIMMED.store(false, Ordering::Relaxed);
        return;
    }
    let work = move || {
        let mut total_len = 0u64;
        for (at, len) in views {
            // SAFETY: each view lives as long as `LIBRARY`, which is never
            // dropped. Unlocking pages that are not locked fails, as expected,
            // and takes them out of the working set: the documented way to let
            // pages of a mapped file go.
            unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, len) };
            total_len += len as u64;
        }
        TRIMMED_BYTES.fetch_add(total_len, Ordering::Relaxed);
        TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        crate::host::trail(|| format!("pipeline library: mapped files' pages let go from memory ({total_len} bytes)"));
    };
    if std::thread::Builder::new().name("victory-library-trim".into()).spawn(work).is_err() {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

static ACTIVE_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct PipelineActivity;

impl PipelineActivity {
    fn new() -> Self {
        ACTIVE_CALLS.fetch_add(1, Ordering::AcqRel);
        crate::drivercache::loaded();
        Self
    }
}

impl Drop for PipelineActivity {
    fn drop(&mut self) {
        LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        TRIMMED.store(false, Ordering::Relaxed);
        crate::drivercache::loaded();
        ACTIVE_CALLS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Milliseconds since pipeline loading or compilation last completed, or `None`
/// while any pipeline call is in flight or before the first call completes.
pub(crate) fn quiet_ms() -> Option<u64> {
    if ACTIVE_CALLS.load(Ordering::Acquire) > 0 {
        return None;
    }
    let loaded_at = LOADED_AT.load(Ordering::Relaxed);
    if loaded_at == 0 {
        return None;
    }
    Some(crate::host::now_ms().saturating_sub(loaded_at))
}

/// An immutable read-only pipeline library shard (`host-pipelines.bin`, sealed
/// `shards/delta-*.plib`, or `shards/warm-*.plib`): only ever read via
/// `Load*Pipeline`, never stored into or re-serialized during gameplay.
struct ReadOnlyShard {
    library: ID3D12PipelineLibrary1,
    /// The blob the shard was made from: it must outlive the library.
    _blob: Blob,
}

/// The active mutable delta shard where newly compiled PSOs are stored and
/// serialized (`shards/delta-NNNN.plib`, or `host-pipelines.bin` when
/// `VICTORY_LIBRARY_SHARDS=0`).
struct DeltaLibrary {
    library: ID3D12PipelineLibrary1,
    /// The blob the delta was made from: it must outlive the library.
    _blob: Blob,
    /// Destination path for serialization of this delta shard.
    path: PathBuf,
    /// Whether this delta contains at least one stored/loaded PSO, so an empty
    /// delta skips redundant `Load*Pipeline` calls on base-shard misses.
    populated: AtomicBool,
    /// Pipelines stored since the last save.
    added: AtomicU64,
    /// Stores share it and a save takes it alone: the size the library
    /// asks for must still be its size when it is written out.
    saving: RwLock<()>,
}

/// Multi-library lookup set: immutable read-only base shards plus one small
/// mutable delta shard.
struct LibrarySet {
    bases: Vec<ReadOnlyShard>,
    delta: DeltaLibrary,
    /// True in `victory warm` isolated shard workers: only writes `delta.path`
    /// and never touches `early-pipelines.txt` or `slow-pipelines.txt`.
    warm_only: bool,
}

// SAFETY: D3D12 objects are free-threaded, and each library synchronises
// its own calls (see the module's notes); what it does not, two loads of
// one name, is serialised by `same_name`.
unsafe impl Send for LibrarySet {}
// SAFETY: as above; the remaining fields are atomics, immutable paths/blobs,
// and an `RwLock`.
unsafe impl Sync for LibrarySet {}

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (the host's one exception to the library's thread
/// safety: such a load may change that pipeline's entry). Names share 64
/// locks, so two different names seldom wait.
fn same_name(name: &str) -> MutexGuard<'static, ()> {
    static LOADING: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let at = name.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(usize::from(b)));
    LOADING[at % LOADING.len()].lock().unwrap_or_else(|e| e.into_inner())
}

/// With `VICTORY_LIBRARY_LOCK=1`: held by every library call, as before.
fn one_call() -> Option<MutexGuard<'static, ()>> {
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLING: Mutex<()> = Mutex::new(());
    ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_LOCK").is_some_and(|v| v == "1"))
        .then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

const LIBRARY_FILE: &str = "host-pipelines.bin";
/// A saved library that could not replace [`LIBRARY_FILE`] while this run
/// had it mapped (a system that refuses to replace a mapped file): the next
/// start renames it over the library first.
#[cfg(test)]
const NEXT_FILE: &str = "host-pipelines.next";
const SHARDS_DIR: &str = "shards";
const EARLY_FILE: &str = "early-pipelines.txt";
/// Title pipelines listed for an early start, at most.
const EARLY_MAX: usize = 100_000;
/// Default maximum bytes of the mutable delta shard before the next run
/// seals it read-only and starts a fresh delta shard (`VICTORY_LIBRARY_SHARD_MB`).
const DEFAULT_SHARD_MAX_BYTES: u64 = 64 << 20;

fn shards_enabled_from(raw: Option<&str>) -> bool {
    raw.map(str::trim).filter(|v| !v.is_empty()).is_none_or(|v| v != "0")
}

/// Whether sharded `.plib` storage is enabled (ON by default;
/// `VICTORY_LIBRARY_SHARDS=0` reverts to monolithic `host-pipelines.bin` saves).
fn shards_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| shards_enabled_from(std::env::var("VICTORY_LIBRARY_SHARDS").ok().as_deref()))
}

fn shard_max_bytes_from(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map(|mb| mb.max(1) << 20)
        .unwrap_or(DEFAULT_SHARD_MAX_BYTES)
}

fn shard_max_bytes() -> u64 {
    static MAX: OnceLock<u64> = OnceLock::new();
    *MAX.get_or_init(|| shard_max_bytes_from(std::env::var("VICTORY_LIBRARY_SHARD_MB").ok().as_deref()))
}

fn warm_shard_name() -> Option<&'static str> {
    static NAME: OnceLock<Option<String>> = OnceLock::new();
    NAME.get_or_init(|| {
        std::env::var("VICTORY_WARM_SHARD")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty() && v != "0")
    })
    .as_deref()
}

fn parse_delta_index(file_name: &str) -> Option<u32> {
    let stem = file_name.strip_prefix("delta-")?.strip_suffix(".plib")?;
    if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    stem.parse().ok()
}

fn delta_file_name(index: u32) -> String {
    format!("delta-{index:04}.plib")
}

/// Promotes a sibling `.next` file over `path` if a previous save could not
/// replace a mapped file in place.
fn promote_next_file(path: &Path) {
    let next = path.with_extension("next");
    if next.exists() && std::fs::rename(&next, path).is_err() {
        tracing::warn!(
            path = %path.display(),
            "the host pipeline library saved last could not take the old one's place"
        );
    }
}

/// Promotes any pending `*.next` shard files in `shards_dir` over their
/// target `*.plib` files before shard discovery.
fn promote_next_in_dir(shards_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(shards_dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "next") {
            let target = path.with_extension("plib");
            if std::fs::rename(&path, &target).is_err() {
                tracing::warn!(
                    path = %target.display(),
                    "a saved host pipeline shard could not take the old one's place"
                );
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ShardPlan {
    read_only: Vec<PathBuf>,
    active_delta_existing: Option<PathBuf>,
    active_delta_path: PathBuf,
}

/// Plans which `.bin`/`.plib` files are opened as immutable read-only bases
/// and which file backs the mutable delta shard.
fn plan_shards(dir: &Path, max_delta_bytes: u64, sharded: bool) -> ShardPlan {
    let base = dir.join(LIBRARY_FILE);
    promote_next_file(&base);
    if !sharded {
        let active_delta_existing =
            std::fs::metadata(&base).is_ok_and(|m| m.is_file() && m.len() > 0).then(|| base.clone());
        return ShardPlan {
            read_only: Vec::new(),
            active_delta_existing,
            active_delta_path: base,
        };
    }
    let mut read_only = Vec::new();
    if std::fs::metadata(&base).is_ok_and(|m| m.is_file() && m.len() > 0) {
        read_only.push(base);
    }
    let shards_dir = dir.join(SHARDS_DIR);
    promote_next_in_dir(&shards_dir);
    let mut deltas: Vec<(u32, PathBuf)> = Vec::new();
    let mut others: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&shards_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() > 0) {
                continue;
            }
            if path.extension().is_none_or(|ext| ext != "plib") {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(index) = parse_delta_index(name) {
                deltas.push((index, path));
            } else {
                others.push(path);
            }
        }
    }
    deltas.sort_by_key(|&(idx, _)| idx);
    others.sort();
    let (active_delta_existing, active_delta_path) = if let Some((last_idx, last_path)) = deltas.pop() {
        for (_, sealed) in deltas {
            read_only.push(sealed);
        }
        let last_len = std::fs::metadata(&last_path).map_or(0, |m| m.len());
        if last_len < max_delta_bytes {
            (Some(last_path.clone()), last_path)
        } else {
            read_only.push(last_path);
            (None, shards_dir.join(delta_file_name(last_idx.saturating_add(1))))
        }
    } else {
        (None, shards_dir.join(delta_file_name(0)))
    };
    read_only.extend(others);
    ShardPlan {
        read_only,
        active_delta_existing,
        active_delta_path,
    }
}

static LIBRARY: OnceLock<Option<LibrarySet>> = OnceLock::new();

/// The host's pipeline library set, made on first use.
///
/// `VICTORY_LIBRARY=0`: none, said once. Every pipeline is then made
/// ([`pipeline`]), nothing is saved, the early and slow lists included
/// ([`save`]), and there are no pages to let go ([`trim`]): for measuring
/// the run's memory and frames without the library.
fn library() -> Option<&'static LibrarySet> {
    LIBRARY
        .get_or_init(|| {
            if std::env::var_os("VICTORY_LIBRARY").is_some_and(|v| v == "0") {
                tracing::info!("no host pipeline library (VICTORY_LIBRARY=0): pipelines not kept");
                return None;
            }
            let _opening = crate::timeline::span("pipeline: open the host pipeline library");
            let device = crate::host::host()?.device.cast::<ID3D12Device1>().ok()?;
            let set = open_set(
                &device,
                DIR.get().map(PathBuf::as_path),
                shard_max_bytes(),
                shards_enabled(),
                warm_shard_name(),
                true,
            );
            if set.is_none() {
                tracing::warn!("no host pipeline library: pipelines are not kept");
            }
            set
        })
        .as_ref()
}

fn create_plib(device: &ID3D12Device1, bytes: &[u8]) -> windows::core::Result<ID3D12PipelineLibrary1> {
    // SAFETY: the bytes outlive the library (kept beside it in `Blob`).
    unsafe { device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(bytes)?.cast() }
}

/// Opens a mutable delta library from `blob`, or an empty one if the host
/// rejects the blob (adapter/driver change or damage).
fn open_delta(device: &ID3D12Device1, blob: Blob, path: PathBuf) -> Option<DeltaLibrary> {
    if !blob.bytes().is_empty() {
        match create_plib(device, blob.bytes()) {
            Ok(library) => {
                return Some(DeltaLibrary {
                    library,
                    _blob: blob,
                    path,
                    populated: AtomicBool::new(true),
                    added: AtomicU64::new(0),
                    saving: RwLock::new(()),
                });
            }
            Err(e) => tracing::info!(
                path = %path.display(),
                error = %e,
                "host pipeline delta rejected; starting an empty one"
            ),
        }
    }
    // The rejected bytes are let go (a mapped file is unmapped) before the
    // empty library is made: nothing reads them any more.
    drop(blob);
    let library = create_plib(device, &[]).ok()?;
    Some(DeltaLibrary {
        library,
        _blob: Blob::None,
        path,
        populated: AtomicBool::new(false),
        added: AtomicU64::new(0),
        saving: RwLock::new(()),
    })
}

/// Opens the read-only base shards and the mutable delta shard in `dir`.
fn open_set(
    device: &ID3D12Device1,
    dir: Option<&Path>,
    max_delta_bytes: u64,
    sharded: bool,
    warm_shard: Option<&str>,
    record_globals: bool,
) -> Option<LibrarySet> {
    if let (Some(dir), Some(shard_name)) = (dir, warm_shard) {
        let path = dir.join(SHARDS_DIR).join(shard_name);
        let delta = open_delta(device, Blob::None, path)?;
        return Some(LibrarySet {
            bases: Vec::new(),
            delta,
            warm_only: true,
        });
    }
    let Some(dir) = dir else {
        let delta = open_delta(device, Blob::None, PathBuf::new())?;
        return Some(LibrarySet {
            bases: Vec::new(),
            delta,
            warm_only: false,
        });
    };
    let plan = plan_shards(dir, max_delta_bytes, sharded);
    let mut bases = Vec::with_capacity(plan.read_only.len());
    let mut total_bytes = 0u64;
    let mut any_mapped = false;
    for path in &plan.read_only {
        let blob = Blob::of_path(path);
        if blob.bytes().is_empty() {
            continue;
        }
        match create_plib(device, blob.bytes()) {
            Ok(library) => {
                total_bytes += blob.bytes().len() as u64;
                if matches!(blob, Blob::Mapped(_)) {
                    any_mapped = true;
                    if record_globals {
                        register_mapped_view(&blob);
                    }
                }
                bases.push(ReadOnlyShard { library, _blob: blob });
            }
            Err(e) => {
                tracing::info!(
                    path = %path.display(),
                    error = %e,
                    "host pipeline base shard rejected; skipping"
                );
                drop(blob);
            }
        }
    }
    let delta_blob = plan
        .active_delta_existing
        .as_deref()
        .map_or(Blob::None, Blob::of_path);
    let delta = open_delta(device, delta_blob, plan.active_delta_path)?;
    if !delta._blob.bytes().is_empty() {
        total_bytes += delta._blob.bytes().len() as u64;
        if matches!(delta._blob, Blob::Mapped(_)) {
            any_mapped = true;
            if record_globals {
                register_mapped_view(&delta._blob);
            }
        }
    }
    if record_globals {
        BLOB.store(total_bytes, Ordering::Relaxed);
        if any_mapped {
            LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        }
        if total_bytes > 0 {
            tracing::info!(
                bytes = total_bytes,
                base_shards = bases.len(),
                delta = %delta.path.display(),
                delta_populated = delta.populated.load(Ordering::Relaxed),
                mapped = any_mapped,
                "host pipeline library loaded"
            );
        } else {
            tracing::info!(
                delta = %delta.path.display(),
                "no host pipeline library yet; starting an empty one"
            );
        }
    }
    Some(LibrarySet {
        bases,
        delta,
        warm_only: false,
    })
}

/// Attempts `load` across immutable base shards first (hitting `host-pipelines.bin`
/// in one call on existing caches), then the mutable delta shard if populated.
fn load_from_set(
    set: &LibrarySet,
    wide: PCWSTR,
    load: &mut impl FnMut(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let mut last_err = None;
    for base in &set.bases {
        match load(&base.library, wide) {
            Ok(pso) => return Ok(pso),
            Err(e) => last_err = Some(e),
        }
    }
    if set.delta.populated.load(Ordering::Acquire) || last_err.is_none() {
        return load(&set.delta.library, wide);
    }
    Err(last_err.unwrap())
}

/// A pipeline's name in the library: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The pipeline named `name`: loaded from the library set by `load` if it is
/// there with the same description, else made by `create` and stored into the
/// mutable delta shard.
pub(crate) fn pipeline(
    name: &str,
    mut load: impl FnMut(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let _activity = PipelineActivity::new();
    let create = || {
        let _creating = crate::timeline::span("pipeline: create a PSO in the driver");
        create()
    };
    let wide = HSTRING::from(name);
    let Some(library) = library() else {
        MADE.fetch_add(1, Ordering::Relaxed);
        return create();
    };
    let began = std::time::Instant::now();
    let loaded = {
        let mut loading = crate::timeline::span("pipeline: acquire library load guards");
        let _all = one_call();
        let _one = same_name(name);
        let _call = call("load", name);
        loading.next("pipeline: load a PSO from the driver library");
        load_from_set(library, PCWSTR(wide.as_ptr()), &mut load)
    };
    // The load read the library's file (see `trim`).
    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
    TRIMMED.store(false, Ordering::Relaxed);
    let refused = match loaded {
        Ok(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!("pipeline library: loaded {label} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3)
            });
            return Ok(pso);
        }
        Err(e) => e,
    };
    // Compiled outside any lock: compiles take up to seconds.
    let pso = {
        let _call = call("make", name);
        create()?
    };
    MADE.fetch_add(1, Ordering::Relaxed);
    crate::host::trail(|| {
        let label = LABEL.with(|l| l.borrow().clone());
        format!(
            "pipeline library: made {label} in {:.1} ms (the library did not load it: {refused})",
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let mut storing = crate::timeline::span("pipeline: acquire library store guards");
    let _all = one_call();
    if stores_later() {
        let made = Later(wide, pso.clone());
        let stored = |Later(wide, pso)| store_delta(&library.delta, &wide, &pso);
        store_or_defer(&library.delta.saving, &LATER, made, stored);
        return Ok(pso);
    }
    let _stores = library.delta.saving.read().unwrap_or_else(|e| e.into_inner());
    storing.next("pipeline: store a PSO in the driver library");
    store_delta(&library.delta, &wide, &pso);
    Ok(pso)
}

/// Stores `pso` as `wide` into `delta`; the caller holds [`one_call`] and a
/// read of `delta.saving`, in that order.
fn store_delta(delta: &DeltaLibrary, wide: &HSTRING, pso: &ID3D12PipelineState) {
    let _call = call("store", &wide.to_string_lossy());
    // SAFETY: a live pipeline; a name already stored (a description that
    // differs, or one made twice at once) is refused, which leaves the
    // library as it was.
    if unsafe { delta.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_ok() {
        delta.populated.store(true, Ordering::Release);
        delta.added.fetch_add(1, Ordering::Relaxed);
    }
}

fn stores_later_from(store_later: Option<&str>, legacy: Option<&str>) -> bool {
    if let Some(v) = store_later.map(str::trim).filter(|v| !v.is_empty()) {
        return v != "0";
    }
    if let Some(v) = legacy.map(str::trim).filter(|v| !v.is_empty()) {
        return v != "0";
    }
    true
}

/// Whether a pipeline made while a save holds the delta library is handed out
/// at once and stored by the save ([`store_later`]) instead of waiting for it.
/// ON by default; `VICTORY_STORE_LATER=0` (or `VICTORY_LIBRARY_STORE_LATER=0`)
/// turns it off. With `VICTORY_LIBRARY_LOCK=1` it changes nothing: a save holds
/// [`one_call`] throughout, and the store waits on that first.
fn stores_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let primary = std::env::var("VICTORY_STORE_LATER").ok();
        let legacy = std::env::var("VICTORY_LIBRARY_STORE_LATER").ok();
        stores_later_from(primary.as_deref(), legacy.as_deref())
    })
}

/// A pipeline made while a save held the library, with its name: stored by
/// the next save ([`store_later`]).
struct Later(HSTRING, ID3D12PipelineState);
// SAFETY: D3D12 objects are free-threaded; it is only moved into and out
// of `LATER`.
unsafe impl Send for Later {}

static LATER: Mutex<Vec<Later>> = Mutex::new(Vec::new());
static LATER_PENDING: AtomicBool = AtomicBool::new(false);

/// Stores `item` under a read of `saving`, or, while a save holds it alone,
/// puts it in `later` without waiting.
fn store_or_defer<T>(saving: &RwLock<()>, later: &Mutex<Vec<T>>, item: T, store: impl FnOnce(T)) {
    let _stores = match saving.try_read() {
        Ok(stores) => stores,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let mut q = later.lock().unwrap_or_else(|e| e.into_inner());
            q.push(item);
            LATER_PENDING.store(true, Ordering::Release);
            return;
        }
    };
    store(item);
}

/// Takes everything in `later` and stores each under `locks` (nothing taken
/// when there is nothing to store). What a store refuses is dropped.
fn drain<T, G>(later: &Mutex<Vec<T>>, locks: impl FnOnce() -> G, mut store: impl FnMut(T)) {
    let items = std::mem::take(&mut *later.lock().unwrap_or_else(|e| e.into_inner()));
    if items.is_empty() {
        return;
    }
    let _locks = locks();
    for item in items {
        store(item);
    }
}

/// Stores the pipelines a save kept waiting ([`stores_later`]), under
/// [`one_call`] then a read of `delta.saving`, as [`pipeline`] does. A name
/// stored meanwhile (made again by another thread) is refused, as there.
fn store_later(delta: &DeltaLibrary, force: bool) {
    if !force && !LATER_PENDING.swap(false, Ordering::AcqRel) {
        return;
    }
    if force {
        LATER_PENDING.store(false, Ordering::Release);
    }
    let locks = || {
        let all = one_call();
        let stores = delta.saving.read();
        (all, stores.unwrap_or_else(|e| e.into_inner()))
    };
    let stored = |Later(wide, pso)| store_delta(delta, &wide, &pso);
    drain(&LATER, locks, stored);
}

/// Dedicated low-priority background saver so periodic `.plib` serialization
/// never stalls render/submit or pipeline worker threads, and `Drop` drains
/// any pending save before joining.
struct AsyncSaver {
    inner: Arc<(Mutex<SaverState>, Condvar)>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

struct SaverState {
    pending: bool,
    shutdown: bool,
}

impl AsyncSaver {
    fn start(name: &str, mut run: impl FnMut() + Send + 'static) -> std::io::Result<Self> {
        let inner = Arc::new((
            Mutex::new(SaverState {
                pending: false,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let bg = Arc::clone(&inner);
        let handle = std::thread::Builder::new().name(name.into()).spawn(move || {
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
            }
            let (lock, wake) = &*bg;
            loop {
                let should_run = {
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !st.pending && !st.shutdown {
                        st = wake.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    if st.pending {
                        st.pending = false;
                        true
                    } else {
                        false
                    }
                };
                if should_run {
                    run();
                    continue;
                }
                break;
            }
        })?;
        Ok(Self {
            inner,
            worker: Mutex::new(Some(handle)),
        })
    }

    fn notify(&self) {
        let (lock, wake) = &*self.inner;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.pending = true;
        wake.notify_one();
    }
}

impl Drop for AsyncSaver {
    fn drop(&mut self) {
        {
            let (lock, wake) = &*self.inner;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            wake.notify_one();
        }
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

static SAVE_MUTEX: Mutex<()> = Mutex::new(());
static SAVER: OnceLock<Option<AsyncSaver>> = OnceLock::new();

/// How often a save may come: `VICTORY_LIBRARY_SAVE_S` seconds, 20 by
/// default and at least 5.
fn save_every() -> std::time::Duration {
    static EVERY: OnceLock<std::time::Duration> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let value = std::env::var("VICTORY_LIBRARY_SAVE_S").ok();
        std::time::Duration::from_secs(save_seconds(value.as_deref()))
    })
}

fn save_seconds(value: Option<&str>) -> u64 {
    let seconds = value.and_then(|v| v.trim().parse().ok());
    seconds.unwrap_or(20).max(5)
}

/// Serializes `delta` to a sibling `.tmp` file under `delta.saving.write()`
/// and atomically renames it over `delta.path` (or `.next` if locked).
/// Returns `Ok(None)` if `delta.added == 0`.
fn flush_delta_to_disk(delta: &DeltaLibrary) -> std::io::Result<Option<(usize, bool)>> {
    if delta.path.as_os_str().is_empty() {
        return Ok(None);
    }
    let tmp = delta.path.with_extension("tmp");
    let size = {
        let _all = one_call();
        // No store between asking the size and writing; loads go on.
        let _alone = delta.saving.write().unwrap_or_else(|e| e.into_inner());
        if delta.added.load(Ordering::Relaxed) == 0 {
            return Ok(None);
        }
        if let Some(parent) = delta.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // SAFETY: a plain query.
        let size = unsafe { delta.library.GetSerializedSize() };
        let _call = call("serialise", "the delta library");
        let _writing = crate::timeline::span("pipeline: serialize the delta library to disk");
        if let Err(e) = serialise(&delta.library, &tmp, size) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        delta.added.store(0, Ordering::Relaxed);
        size
    };
    let in_place = replace_file(&delta.path, &tmp)?;
    Ok(Some((size, in_place)))
}

/// Schedules an async background save of the delta shard and early list when
/// `now == false` (returning immediately so pipeline workers and render/submit
/// never stall), or performs a synchronous, exhaustive flush when `now == true`
/// (process shutdown / warm shard finish) so zero compiled PSOs are dropped.
pub(crate) fn save(now: bool) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let Some(dir) = DIR.get() else { return };
    let Some(library) = (if now {
        LIBRARY.get().and_then(Option::as_ref)
    } else {
        library()
    }) else {
        return;
    };
    if !now {
        if !USED_CHANGED.load(Ordering::Relaxed)
            && library.delta.added.load(Ordering::Relaxed) == 0
            && !LATER_PENDING.load(Ordering::Relaxed)
        {
            return;
        }
        let last_ms = LAST_MS.load(Ordering::Relaxed);
        let now_ms = crate::host::now_ms();
        if last_ms != 0 && now_ms.saturating_sub(last_ms) < save_every().as_millis() as u64 {
            return;
        }
        {
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            if last.is_some_and(|t| t.elapsed() < save_every()) {
                return;
            }
            *last = Some(std::time::Instant::now());
            LAST_MS.store(crate::host::now_ms().max(1), Ordering::Relaxed);
        }
        let saver = SAVER.get_or_init(|| {
            AsyncSaver::start("victory-library-save", || {
                if let (Some(dir), Some(library)) =
                    (DIR.get(), LIBRARY.get().and_then(Option::as_ref))
                {
                    save_sync(dir, library, false);
                }
            })
            .ok()
        });
        if let Some(saver) = saver {
            saver.notify();
            return;
        }
        save_sync(dir, library, false);
        return;
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        *last = Some(std::time::Instant::now());
        LAST_MS.store(crate::host::now_ms().max(1), Ordering::Relaxed);
    }
    save_sync(dir, library, true);
}

fn save_sync(dir: &Path, library: &LibrarySet, flush_all: bool) {
    let _serial = SAVE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let _saving = crate::timeline::span("pipeline: save the library and early list");
    let max_passes = if flush_all { 3 } else { 1 };
    for pass in 0..max_passes {
        store_later(&library.delta, flush_all);
        let added = library.delta.added.load(Ordering::Relaxed);
        let used_dirty = !library.warm_only && USED_CHANGED.load(Ordering::Relaxed);
        if added == 0 && !used_dirty {
            break;
        }
        if let Err(e) = std::fs::create_dir_all(dir) {
            tracing::warn!(error = %e, "host pipeline library not saved");
            return;
        }
        let (bytes, library_written) = if added == 0 {
            (0usize, Ok(()))
        } else {
            match flush_delta_to_disk(&library.delta) {
                Ok(Some((size, in_place))) => {
                    SAVED.store(size as u64, Ordering::Relaxed);
                    if in_place && matches!(library.delta._blob, Blob::Mapped(_)) {
                        REPLACED[1].store(crate::host::now_ms(), Ordering::Relaxed);
                        REPLACED[0].fetch_add(1, Ordering::Relaxed);
                    }
                    crate::host::trail(|| {
                        format!(
                            "pipeline library: saved delta {} ({size} bytes), {}",
                            library.delta.path.display(),
                            if in_place {
                                "renamed over the shard file"
                            } else {
                                "left beside the shard file for the next start"
                            }
                        )
                    });
                    (size, Ok(()))
                }
                Ok(None) => (0usize, Ok(())),
                Err(e) => {
                    tracing::warn!(error = %e, path = %library.delta.path.display(), "host pipeline delta not serialised");
                    (0usize, Err(e))
                }
            }
        };
        store_later(&library.delta, flush_all);
        if library.warm_only {
            if let Err(e) = library_written {
                tracing::warn!(error = %e, "warm pipeline shard not saved");
            }
            if !flush_all
                || (library.delta.added.load(Ordering::Relaxed) == 0
                    && !LATER_PENDING.load(Ordering::Relaxed))
            {
                break;
            }
            continue;
        }
        // Clear `USED_CHANGED` before reading `used`/`slow` so a concurrent
        // `note_used` during disk I/O stays marked for the next save.
        let write_lists = used_dirty || (pass == 0 && bytes > 0);
        let written = if write_lists {
            USED_CHANGED.store(false, Ordering::Relaxed);
            // Through `used`: a process that asked for none yet (`victory shaders`)
            // must not write the earlier runs' list over with nothing.
            let used: Vec<String> = used_lock()
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .cloned()
                .collect();
            let slow: Vec<String> = slow_lock()
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(key, ms)| format!("{key} {ms}"))
                .collect();
            let res = library_written
                .and_then(|()| write_atomically(&dir.join(SLOW_FILE), slow.join("\n").as_bytes()))
                .and_then(|()| write_atomically(&dir.join(EARLY_FILE), used.join("\n").as_bytes()));
            match &res {
                Ok(()) => tracing::info!(
                    bytes,
                    delta = %library.delta.path.display(),
                    early = used.len(),
                    made = MADE.load(Ordering::Relaxed),
                    loaded = LOADED.load(Ordering::Relaxed),
                    started_early = EARLY.load(Ordering::Relaxed),
                    slow_this_run = SLOW_NOW.load(Ordering::Relaxed),
                    new_static_samplers = super::sampler_order::NEW.load(Ordering::Relaxed),
                    "host pipeline library saved"
                ),
                Err(e) => tracing::warn!(error = %e, "host pipeline library not saved"),
            }
            res
        } else {
            library_written
        };
        if written.is_err()
            || !flush_all
            || (library.delta.added.load(Ordering::Relaxed) == 0
                && !LATER_PENDING.load(Ordering::Relaxed))
        {
            break;
        }
    }
}

/// Writes the library's `size` serialised bytes to the file `tmp`: through
/// a mapping of that file, so that the bytes are the file's pages and not
/// heap memory for the duration of the save; through a buffer where the file
/// cannot be mapped (and with `VICTORY_LIBRARY_MAP=0`).
fn serialise(library: &ID3D12PipelineLibrary1, tmp: &Path, size: usize) -> std::io::Result<()> {
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    if mapped()
        && let Some(mut file) = Mapped::create(tmp, size)
    {
        // SAFETY: a buffer of the size the library asks for.
        return unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed);
    }
    // Fallible: an infallible buffer of the library's whole size aborted
    // the process when the file could not be mapped. The pipelines stay counted
    // as added, and a later save tries again.
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    bytes.resize(size, 0);
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    std::fs::write(tmp, &bytes)
}

/// Renames `tmp` over `path` (cleaning up any stale sibling `.next`), or
/// falls back to `path.with_extension("next")` if `path` cannot be replaced
/// while mapped. Returns `Ok(true)` if replaced in place, `Ok(false)` if left
/// as `.next`.
fn replace_file(path: &Path, tmp: &Path) -> std::io::Result<bool> {
    let next = path.with_extension("next");
    match std::fs::rename(tmp, path) {
        Ok(()) => {
            let _ = std::fs::remove_file(&next);
            Ok(true)
        }
        Err(_) => {
            std::fs::rename(tmp, &next)?;
            Ok(false)
        }
    }
}

/// Renames the written library `tmp` over the legacy library file in `dir`.
#[cfg(test)]
fn replace_library(dir: &Path, tmp: &Path) -> std::io::Result<()> {
    replace_file(&dir.join(LIBRARY_FILE), tmp).map(|_| ())
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a reader never sees a part. Serialised so concurrent worker and
/// shutdown saves do not race on the same staging file or target rename.
fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::AtomicU64;
    static WRITING: Mutex<()> = Mutex::new(());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let _guard = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{n}", std::process::id()));
    let tmp = path.with_file_name(name);
    let res = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// How long each title pipeline that took long to make took, in ms (beside
/// the early list; a key may be there more than once).
const SLOW_FILE: &str = "slow-pipelines.txt";
/// A pipeline that takes this long is one ([`slow`]).
pub(crate) const SLOW_MS: u64 = 1000;
static SLOW: OnceLock<RwLock<std::collections::HashMap<String, u64>>> = OnceLock::new();
/// Title pipelines that took [`SLOW_MS`] or longer to make in this run (with
/// the driver's cache answering, a handful: `sampler_order`).
pub(crate) static SLOW_NOW: AtomicU64 = AtomicU64::new(0);

fn slow_lock() -> &'static RwLock<std::collections::HashMap<String, u64>> {
    SLOW.get_or_init(|| {
        let listed = DIR.get().and_then(|d| std::fs::read_to_string(d.join(SLOW_FILE)).ok()).unwrap_or_default();
        RwLock::new(
            listed
                .lines()
                .filter_map(|l| l.split_once(' '))
                .filter_map(|(key, ms)| Some((key.to_owned(), ms.parse().ok()?)))
                .collect(),
        )
    })
}

/// Whether making the title pipeline with `key` took [`SLOW_MS`] in this or
/// an earlier run.
pub(crate) fn slow(key: &str) -> bool {
    slow_lock().read().unwrap_or_else(|e| e.into_inner()).contains_key(key)
}

/// The title pipeline with `key` took `ms` to make.
pub(crate) fn note_time(key: &str, ms: u64) {
    if ms < SLOW_MS {
        return;
    }
    SLOW_NOW.fetch_add(1, Ordering::Relaxed);
    let lock = slow_lock();
    if lock.read().unwrap_or_else(|e| e.into_inner()).get(key).is_some_and(|&known| ms <= known) {
        return;
    }
    let mut slow = lock.write().unwrap_or_else(|e| e.into_inner());
    let known = slow.entry(key.to_owned()).or_insert(0);
    if ms > *known {
        *known = ms;
        // With the next save of the early list.
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

/// Title pipeline keys requested by draws or dispatches (this run and the last).
static USED: OnceLock<RwLock<HashSet<String>>> = OnceLock::new();
static USED_CHANGED: AtomicBool = AtomicBool::new(false);

fn used_lock() -> &'static RwLock<HashSet<String>> {
    USED.get_or_init(|| {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early");
        RwLock::new(set)
    })
}

/// Whether the title pipeline with `key` was requested in this or an earlier run.
///
/// `VICTORY_EARLY_ALL=1`: every title pipeline is started at creation,
/// requested before or not, so that the driver's own cache holds it for
/// later runs.
pub(crate) fn wanted_early(key: &str) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    if *ALL.get_or_init(|| std::env::var_os("VICTORY_EARLY_ALL").is_some_and(|v| v == "1")) {
        return true;
    }
    used_lock().read().unwrap_or_else(|e| e.into_inner()).contains(key)
}

/// A draw or dispatch requested the title pipeline with `key`.
pub(crate) fn note_used(key: &str) {
    let lock = used_lock();
    {
        let set = lock.read().unwrap_or_else(|e| e.into_inner());
        if set.len() >= EARLY_MAX || set.contains(key) {
            return;
        }
    }
    let mut set = lock.write().unwrap_or_else(|e| e.into_inner());
    if set.len() < EARLY_MAX && set.insert(key.to_owned()) {
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_change_with_what_goes_into_the_pipeline() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        assert_eq!(a, name("graphics", b"root", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps2"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps"], "state2"));
        assert_ne!(a, name("graphics", b"root2", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("mesh", b"root", &[b"vs", b"ps"], "state"));
        // Parts do not run into each other.
        assert_ne!(a, name("graphics", b"root", &[b"vsp", b"s"], "state"));
    }

    #[test]
    fn a_rejected_blob_gives_an_empty_library() {
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let library = open_delta(
            &device,
            Blob::Held(b"not a pipeline library".repeat(16)),
            PathBuf::new(),
        )
        .expect("an empty library");
        // SAFETY: a plain query on a live library.
        assert!(unsafe { library.library.GetSerializedSize() } > 0);
        assert!(matches!(library._blob, Blob::None));
        assert!(!library.populated.load(Ordering::Relaxed));
    }

    /// A mapped file reads as the file's bytes, a file written through a
    /// mapping holds what was written, and the library's file can be
    /// replaced while it is mapped (or the new one waits as the next).
    #[test]
    fn the_library_file_is_mapped_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        assert!(matches!(Blob::of(dir.path()), Blob::None), "no file yet");
        std::fs::write(&path, b"").unwrap();
        assert!(matches!(Blob::of(dir.path()), Blob::None), "an empty file");
        let old: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &old).unwrap();
        let blob = Blob::of(dir.path());
        assert!(matches!(blob, Blob::Mapped(_)) || !mapped());
        assert_eq!(blob.bytes(), &old[..]);
        // A save while the old file is mapped.
        let tmp = path.with_extension("tmp");
        let new: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect();
        {
            let mut file = Mapped::create(&tmp, new.len()).expect("a new file, mapped");
            file.bytes_mut().copy_from_slice(&new);
        }
        assert_eq!(std::fs::read(&tmp).unwrap(), new);
        replace_library(dir.path(), &tmp).unwrap();
        assert!(!tmp.exists());
        // The mapping still reads the old library.
        assert_eq!(blob.bytes(), &old[..]);
        drop(blob);
        // The next start reads the new one, wherever the save left it.
        assert_eq!(Blob::of(dir.path()).bytes(), &new[..]);
        assert!(!dir.path().join(NEXT_FILE).exists());
    }

    /// The bytes at `at` of the pattern the test below writes.
    fn pattern(at: usize, out: &mut [u8]) {
        for (i, word) in out.chunks_exact_mut(4).enumerate() {
            let v = ((at / 4 + i) as u32).wrapping_mul(2_654_435_761).wrapping_add(1);
            word.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A file of `len` bytes (whole MiB) of [`pattern`], written past the
    /// system's cache: none of its pages is in memory afterwards. False
    /// where the folder's file system does not take such writes.
    fn write_uncached(path: &std::path::Path, len: usize) -> bool {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH
        const UNCACHED: u32 = 0x2000_0000 | 0x8000_0000;
        const CHUNK: usize = 1 << 20;
        let Ok(mut file) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(UNCACHED)
            .open(path)
        else {
            return false;
        };
        // Such writes want a buffer on a sector boundary.
        let mut store = vec![0u8; CHUNK + 4096];
        let start = store.as_ptr().align_offset(4096);
        for at in (0..len).step_by(CHUNK) {
            let chunk = &mut store[start..start + CHUNK];
            pattern(at, chunk);
            if file.write_all(chunk).is_err() {
                return false;
            }
        }
        true
    }

    /// The device loss of runs 72, 73 and 82: the library's file is
    /// replaced while it is mapped, and pages of the mapping that were not
    /// in memory then are read afterwards (in the runs: pages the trim let
    /// go and Windows gave to something else). With the file's handle kept
    /// open they still read as the old file. (With it closed, as before,
    /// all but the first few read as zeros on the PC this was found on.)
    #[test]
    fn a_replaced_library_file_still_reads_from_the_disk() {
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        if !write_uncached(&path, LEN) {
            return; // no uncached writes here: nothing to show
        }
        let mapped = Mapped::open_holding(&path, true).expect("the file, mapped");
        // A save: the new library, renamed over the mapped one.
        let tmp = path.with_extension("tmp");
        {
            let mut file = Mapped::create(&tmp, LEN).expect("a new file, mapped");
            file.bytes_mut().fill(0xEE);
        }
        replace_library(dir.path(), &tmp).unwrap();
        // Every page of the old mapping, read for the first time now.
        let mut expected = vec![0u8; 4096];
        for (page, bytes) in mapped.bytes().chunks(4096).enumerate() {
            pattern(page * 4096, &mut expected);
            assert!(bytes == &expected[..], "page {page} of the replaced library no longer reads as the old file");
        }
    }

    #[test]
    fn the_save_interval_is_read_with_a_floor() {
        assert_eq!(save_seconds(None), 20);
        assert_eq!(save_seconds(Some("60")), 60);
        assert_eq!(save_seconds(Some(" 30 ")), 30);
        assert_eq!(save_seconds(Some("5")), 5);
        assert_eq!(save_seconds(Some("1")), 5);
        assert_eq!(save_seconds(Some("0")), 5);
        assert_eq!(save_seconds(Some("")), 20);
        assert_eq!(save_seconds(Some("-3")), 20);
        assert_eq!(save_seconds(Some("ten")), 20);
    }

    /// `VICTORY_LIBRARY_STORE_LATER=1`, with a plain lock for the library's:
    /// a pipeline made during a save is kept, not waited for, and every one
    /// is stored once, by the save that ends it or (when that save returns
    /// early) the next.
    #[test]
    fn pipelines_made_during_a_save_are_stored_once() {
        let saving = RwLock::new(());
        let later: Mutex<Vec<&str>> = Mutex::new(Vec::new());
        let mut stored: Vec<&str> = Vec::new();
        // No save: stored at once.
        store_or_defer(&saving, &later, "a", |n| stored.push(n));
        // A save that returns early holds the library while two are made.
        {
            let _alone = saving.write().unwrap();
            store_or_defer(&saving, &later, "b", |n| stored.push(n));
            store_or_defer(&saving, &later, "c", |n| stored.push(n));
        }
        assert_eq!(stored, ["a"]);
        assert_eq!(later.lock().unwrap().len(), 2);
        store_or_defer(&saving, &later, "d", |n| stored.push(n));
        // The next save: first what the last one kept waiting.
        drain(&later, || saving.read().unwrap(), |n| stored.push(n));
        {
            let _alone = saving.write().unwrap();
            store_or_defer(&saving, &later, "e", |n| stored.push(n));
        }
        drain(&later, || saving.read().unwrap(), |n| stored.push(n));
        // Nothing left: the drain takes no lock.
        let locked = std::cell::Cell::new(false);
        drain(&later, || locked.set(true), |n| stored.push(n));
        assert!(!locked.get());
        assert!(later.lock().unwrap().is_empty());
        stored.sort_unstable();
        assert_eq!(stored, ["a", "b", "c", "d", "e"]);
        // A poisoned lock still stores.
        let _ = std::panic::catch_unwind(|| {
            let _alone = saving.write().unwrap();
            panic!("a save that failed");
        });
        let mut after: Vec<&str> = Vec::new();
        store_or_defer(&saving, &later, "f", |n| after.push(n));
        assert_eq!(after, ["f"]);
    }

    #[test]
    fn concurrent_write_atomically_never_fails_or_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("host-pipelines.bin");
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let target = target.clone();
                std::thread::spawn(move || {
                    let payload = vec![b'a' + t as u8; 4096];
                    for _ in 0..30 {
                        write_atomically(&target, &payload).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let final_bytes = std::fs::read(&target).unwrap();
        assert_eq!(final_bytes.len(), 4096);
        assert!(final_bytes.iter().all(|&b| b == final_bytes[0]));
    }

    #[test]
    fn store_later_defaults_on_and_respects_zero_override() {
        assert!(stores_later_from(None, None), "STORE_LATER must default ON");
        assert!(stores_later_from(Some(""), Some("")));
        assert!(stores_later_from(Some("1"), None));
        assert!(stores_later_from(None, Some("1")));
        assert!(!stores_later_from(Some("0"), None), "VICTORY_STORE_LATER=0 disables");
        assert!(!stores_later_from(Some(" 0 "), None));
        assert!(!stores_later_from(None, Some("0")), "VICTORY_LIBRARY_STORE_LATER=0 disables");
        assert!(stores_later_from(Some("1"), Some("0")), "primary env takes precedence");
        assert!(!stores_later_from(Some("0"), Some("1")));

        assert!(shards_enabled_from(None));
        assert!(shards_enabled_from(Some("1")));
        assert!(!shards_enabled_from(Some("0")));
        assert_eq!(shard_max_bytes_from(None), DEFAULT_SHARD_MAX_BYTES);
        assert_eq!(shard_max_bytes_from(Some("32")), 32 << 20);
        assert_eq!(shard_max_bytes_from(Some("0")), 1 << 20);
    }

    #[test]
    fn async_saver_offloads_and_flushes_on_drop() {
        let runs = Arc::new(AtomicU64::new(0));
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let runs_bg = Arc::clone(&runs);
        let saver = AsyncSaver::start("victory-library-save-test", move || {
            let n = runs_bg.fetch_add(1, Ordering::AcqRel) + 1;
            if n == 1 {
                let _ = started_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            }
        })
        .unwrap();

        // First notify kicks off the background worker without blocking the caller.
        saver.notify();
        started_rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        // Second notify while the first save is blocked returns immediately and
        // queues a follow-up flush that must complete before `Drop` returns.
        saver.notify();
        release_tx.send(()).unwrap();
        drop(saver);
        assert_eq!(runs.load(Ordering::Acquire), 2, "Drop must flush queued save before returning");
    }

    #[test]
    fn sharded_plan_preserves_base_and_rotates_full_delta() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join(LIBRARY_FILE);
        let shards = dir.path().join(SHARDS_DIR);
        std::fs::write(&base, b"monolithic-base").unwrap();

        // Run 1: existing host-pipelines.bin becomes read-only base; new delta-0000.plib.
        let p1 = plan_shards(dir.path(), 1024, true);
        assert_eq!(p1.read_only, vec![base.clone()]);
        assert_eq!(p1.active_delta_existing, None);
        assert_eq!(p1.active_delta_path, shards.join("delta-0000.plib"));

        // Run 2: small delta-0000.plib (< limit) is reused as active delta; warm shard is read-only.
        std::fs::create_dir_all(&shards).unwrap();
        let d0 = shards.join("delta-0000.plib");
        let warm = shards.join("warm-abcd1234-000000.plib");
        std::fs::write(&d0, [1u8; 256]).unwrap();
        std::fs::write(&warm, [2u8; 128]).unwrap();
        // Pending `.next` for delta-0000 promotes over delta-0000.plib first.
        std::fs::write(d0.with_extension("next"), [3u8; 512]).unwrap();
        let p2 = plan_shards(dir.path(), 1024, true);
        assert_eq!(p2.read_only, vec![base.clone(), warm.clone()]);
        assert_eq!(p2.active_delta_existing, Some(d0.clone()));
        assert_eq!(p2.active_delta_path, d0);
        assert_eq!(std::fs::metadata(&d0).unwrap().len(), 512);

        // Run 3: delta-0000.plib reaches limit -> sealed as read-only, opens delta-0001.plib.
        std::fs::write(&d0, [4u8; 1024]).unwrap();
        let p3 = plan_shards(dir.path(), 1024, true);
        assert_eq!(p3.read_only, vec![base.clone(), d0, warm]);
        assert_eq!(p3.active_delta_existing, None);
        assert_eq!(p3.active_delta_path, shards.join("delta-0001.plib"));

        // Legacy monolithic rollback (`VICTORY_LIBRARY_SHARDS=0`).
        let legacy = plan_shards(dir.path(), 1024, false);
        assert!(legacy.read_only.is_empty());
        assert_eq!(legacy.active_delta_existing, Some(base.clone()));
        assert_eq!(legacy.active_delta_path, base);
    }

    #[test]
    fn sharded_plib_round_trip_persistence() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::core::s;

        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let compile_cs = |src: &str| -> ID3DBlob {
            let mut blob: Option<ID3DBlob> = None;
            unsafe {
                D3DCompile(
                    src.as_ptr().cast(),
                    src.len(),
                    s!("shard_test"),
                    None,
                    None,
                    s!("main"),
                    s!("cs_5_1"),
                    0,
                    0,
                    &mut blob,
                    None,
                )
                .expect("compile test CS");
            }
            blob.expect("CS bytecode blob")
        };
        let make_pso = |src: &str| -> (ID3D12RootSignature, ID3DBlob, ID3D12PipelineState) {
            let blob = compile_cs(src);
            let bytes = unsafe {
                std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            };
            let root: ID3D12RootSignature =
                unsafe { device.CreateRootSignature(0, bytes) }.expect("root sig");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: unsafe { blob.GetBufferPointer() },
                    BytecodeLength: unsafe { blob.GetBufferSize() },
                },
                ..Default::default()
            };
            let pso = unsafe { device.CreateComputePipelineState(&desc) }.expect("compute PSO");
            (root, blob, pso)
        };
        let make_desc = |root: &ID3D12RootSignature, blob: &ID3DBlob| -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
            D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(root) },
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: unsafe { blob.GetBufferPointer() },
                    BytecodeLength: unsafe { blob.GetBufferSize() },
                },
                ..Default::default()
            }
        };

        let (root_a, blob_a, pso_a) =
            make_pso("#define RS \"\"\n[RootSignature(RS)][numthreads(1,1,1)] void main() {}");
        let (root_b, blob_b, pso_b) =
            make_pso("#define RS \"\"\n[RootSignature(RS)][numthreads(2,1,1)] void main() {}");
        let desc_a = make_desc(&root_a, &blob_a);
        let desc_b = make_desc(&root_b, &blob_b);
        let name_a = HSTRING::from("sharded_test_pso_a");
        let name_b = HSTRING::from("sharded_test_pso_b");
        let name_w = HSTRING::from("sharded_test_pso_warm");

        let dir = tempfile::tempdir().unwrap();
        // Run 1: store pso_a in delta-0000.plib and flush to disk.
        {
            let set = open_set(&device, Some(dir.path()), 64 << 20, true, None, false).unwrap();
            assert!(set.bases.is_empty());
            store_delta(&set.delta, &name_a, &pso_a);
            let (written, _) = flush_delta_to_disk(&set.delta).unwrap().expect("delta-0000 written");
            assert!(written > 0);
            assert!(dir.path().join(SHARDS_DIR).join("delta-0000.plib").is_file());
        }

        // Run 2: force-seal delta-0000.plib (limit=1 B) -> loads pso_a from read-only base,
        // stores pso_b into fresh delta-0001.plib and flushes to disk.
        {
            let set = open_set(&device, Some(dir.path()), 1, true, None, false).unwrap();
            assert_eq!(set.bases.len(), 1, "delta-0000.plib must be sealed as read-only base");
            assert!(!set.delta.populated.load(Ordering::Relaxed));
            assert!(set.delta.path.ends_with("delta-0001.plib"));
            let loaded_a = load_from_set(&set, PCWSTR(name_a.as_ptr()), &mut |lib, n| unsafe {
                lib.LoadComputePipeline(n, &desc_a)
            });
            assert!(loaded_a.is_ok(), "pso_a must load from sealed read-only shard");
            store_delta(&set.delta, &name_b, &pso_b);
            let (written, _) = flush_delta_to_disk(&set.delta).unwrap().expect("delta-0001 written");
            assert!(written > 0);
        }

        // Warm worker: writes standalone warm-*.plib without mapping base shards.
        {
            let warm = open_set(
                &device,
                Some(dir.path()),
                64 << 20,
                true,
                Some("warm-test-000000.plib"),
                false,
            )
            .unwrap();
            assert!(warm.warm_only);
            assert!(warm.bases.is_empty());
            store_delta(&warm.delta, &name_w, &pso_b);
            let (written, _) = flush_delta_to_disk(&warm.delta).unwrap().expect("warm shard written");
            assert!(written > 0);
        }

        // Run 3: loads pso_a (sealed delta-0000), pso_warm (warm shard), and pso_b (active delta-0001).
        {
            let set = open_set(&device, Some(dir.path()), 64 << 20, true, None, false).unwrap();
            assert_eq!(set.bases.len(), 2, "sealed delta-0000 + warm shard");
            assert!(set.delta.populated.load(Ordering::Relaxed));
            assert!(set.delta.path.ends_with("delta-0001.plib"));
            assert!(
                load_from_set(&set, PCWSTR(name_a.as_ptr()), &mut |lib, n| unsafe {
                    lib.LoadComputePipeline(n, &desc_a)
                })
                .is_ok()
            );
            assert!(
                load_from_set(&set, PCWSTR(name_b.as_ptr()), &mut |lib, n| unsafe {
                    lib.LoadComputePipeline(n, &desc_b)
                })
                .is_ok()
            );
            assert!(
                load_from_set(&set, PCWSTR(name_w.as_ptr()), &mut |lib, n| unsafe {
                    lib.LoadComputePipeline(n, &desc_b)
                })
                .is_ok()
            );
        }
    }
}
