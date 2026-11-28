//! In-game F1 settings menu for VIctory-AMD (available in both release and
//! diagnostics builds).
//!
//! Press F1 while the game window has focus to open/close:
//! - Up/Down select a row
//! - Left/Right change a setting (saved immediately to `VICTORY_MENU_FILE`)
//! - Enter runs actions (SAVE, SAVE AND RESTART, RESET DEFAULTS, CLOSE)
//! - Esc closes the menu
//!
//! While open, `crate::SETTINGS_MENU_OPEN` suppresses keyboard input to the
//! title. When closed, a compact top-left `FPS: XX.X` indicator is drawn if
//! `VICTORY_FPS_LINE` is enabled (toggleable live from the menu).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_DOWN, VK_ESCAPE, VK_F1, VK_LEFT, VK_RETURN, VK_RIGHT, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{colours, glyph};
use super::{Host, HostList, transition};

const GLYPH: (u32, u32) = (5, 7);
const CELL: (u32, u32) = (6, 9);
const COLUMNS: u32 = 58;
const RIM: u32 = 4;
const UPLOADS: usize = 4;
const REPO: &str = "VICTORY-AMD  (F1 SETTINGS)";

const CONSOLE: &str = "VICTORY_MENU_CONSOLE";
const X_RES: &str = "VICTORY_MENU_RES";
const S_RES: &str = "VICTORY_MENU_S_RES";
const FPS_LINE: &str = "VICTORY_FPS_LINE";

struct Item {
    var: &'static str,
    label: &'static str,
    values: &'static [(&'static str, &'static str)],
    live: bool,
}

const ON_OFF: &[(&str, &str)] = &[("1", "ON"), ("0", "OFF")];
const OFF_ON: &[(&str, &str)] = &[("0", "OFF"), ("1", "ON")];

#[rustfmt::skip]
const ITEMS: &[Item] = &[
    Item { var: CONSOLE, label: "CONSOLE PROFILE", values: &[("series-x", "SERIES X"), ("series-s", "SERIES S (FASTER)")], live: false },
    Item { var: X_RES, label: "SERIES X PICTURE", values: &[("1080to1440", "1080P TO 1440P"), ("1440", "2560X1440 NATIVE"), ("900to1440", "900P TO 1440P"), ("720to1440", "720P TO 1440P"), ("4k", "3840X2160 (4K)")], live: false },
    Item { var: S_RES, label: "SERIES S PICTURE", values: &[("720", "1280X720 (STOCK)"), ("626", "1113X626 (FAST)"), ("540", "960X540 (FASTEST)"), ("900", "1600X900"), ("1080", "1920X1080")], live: false },
    Item { var: "VICTORY_FRAME_INTERVAL_MS", label: "FRAME RATE CAP", values: &[("0", "UNCAPPED"), ("16.667", "60 FPS"), ("25", "40 FPS"), ("33.333", "30 FPS")], live: false },
    Item { var: FPS_LINE, label: "FPS COUNTER (TOP LEFT)", values: ON_OFF, live: true },
    Item { var: "VICTORY_ENHANCED_BARRIERS", label: "ENHANCED BARRIERS (RDNA2)", values: ON_OFF, live: false },
    Item { var: "VICTORY_EXACT_RAW_TWINS", label: "EXACT RAW TWINS (FOLIAGE)", values: ON_OFF, live: false },
    Item { var: "VICTORY_MOUSE_CAMERA", label: "MOUSE CAMERA (F8/MMB)", values: ON_OFF, live: false },
    Item { var: "VICTORY_AMBIENT", label: "AMBIENT LIGHT", values: &[("0.60", "0.60"), ("0.80", "0.80"), ("0.50", "0.50"), ("0.0", "OFF")], live: false },
    Item { var: "VICTORY_AMBIENT_REFLECT", label: "AMBIENT REFLECTIONS", values: &[("0.50", "0.50"), ("0.70", "0.70"), ("0.30", "0.30"), ("0.0", "OFF")], live: false },
    Item { var: "VICTORY_EXPOSURE_MAX_EV_X10", label: "EXPOSURE CEILING (-EV)", values: &[("120", "-12.0 EV"), ("100", "-10.0 EV"), ("140", "-14.0 EV"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_HDR_SCRUB_MAX", label: "HDR BLOOM CAP", values: &[("16", "16"), ("8", "8"), ("32", "32"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_TEXTURE_ROOM_PERCENT", label: "VRAM TEXTURE ROOM", values: &[("93", "93%"), ("90", "90%"), ("95", "95%"), ("86", "86%")], live: false },
    Item { var: "VICTORY_MENU_HIGH_PRIO", label: "HIGH CPU PRIORITY", values: OFF_ON, live: false },
];

const ACTIONS: &[&str] = &[
    "SAVE AND RESTART GAME",
    "SAVE SETTINGS (NEXT START)",
    "RESET TO AMD DEFAULTS",
    "CLOSE MENU",
];

const VISIBLE_ITEMS: usize = ITEMS.len() - 1; // X_RES or S_RES hidden depending on CONSOLE
const LINES: u32 = (VISIBLE_ITEMS + ACTIONS.len() + 7) as u32;

const fn size(scale: u32) -> (u32, u32) {
    ((COLUMNS * CELL.0 + 2 * RIM) * scale, (LINES * CELL.1 + 2 * RIM) * scale)
}

fn fps_line_on() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| AtomicBool::new(std::env::var_os(FPS_LINE).is_none_or(|v| v != "0")))
}

fn fps_line() -> Option<String> {
    if !fps_line_on().load(Ordering::Relaxed) {
        return None;
    }
    let tenths = super::METER_FPS_TENTHS.load(Ordering::Relaxed);
    if tenths == 0 {
        return None;
    }
    Some(format!("FPS: {:.1}", f64::from(tenths) / 10.0))
}

fn focused() -> bool {
    let mut pid = 0u32;
    // SAFETY: plain Win32 query on foreground HWND.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut pid) };
    pid == std::process::id()
}

fn settings_file() -> Option<PathBuf> {
    std::env::var_os("VICTORY_MENU_FILE")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn read_saved(path: &std::path::Path) -> std::collections::BTreeMap<String, String> {
    let mut out = std::collections::BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return out;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            out.insert(k.trim().to_owned(), v.trim().to_owned());
        }
    }
    out
}

fn spawn_restart() -> std::io::Result<()> {
    let play = std::env::var("VICTORY_MENU_PLAY")
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::NotFound, "VICTORY_MENU_PLAY not set"))?;
    let args = std::env::var("VICTORY_MENU_ARGS").unwrap_or_default();
    let cmdline = if args.is_empty() {
        format!("\"{play}\"")
    } else {
        format!("\"{play}\" {args}")
    };
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        CREATE_NEW_CONSOLE, CreateProcessW, PROCESS_INFORMATION, STARTUPINFOW,
    };
    let mut wide: Vec<u16> = cmdline.encode_utf16().chain(Some(0)).collect();
    // SAFETY: plain zero-initialized Win32 structs.
    let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
    si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: mutable NUL-terminated UTF-16 command line; detached console.
    let ok = unsafe {
        CreateProcessW(
            std::ptr::null(),
            wide.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            CREATE_NEW_CONSOLE,
            std::ptr::null(),
            std::ptr::null(),
            &si,
            &mut pi,
        )
    };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: valid handles returned by CreateProcessW.
    unsafe {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    Ok(())
}

fn lit(lines: &[String], x: u32, y: u32) -> bool {
    let (Some(x), Some(y)) = (x.checked_sub(RIM), y.checked_sub(RIM)) else {
        return false;
    };
    if x % CELL.0 >= GLYPH.0 || y % CELL.1 >= GLYPH.1 || x / CELL.0 >= COLUMNS {
        return false;
    }
    let Some(&c) = lines
        .get((y / CELL.1) as usize)
        .and_then(|l| l.as_bytes().get((x / CELL.0) as usize))
    else {
        return false;
    };
    (glyph(c.to_ascii_uppercase())[(y % CELL.1) as usize] >> (GLYPH.0 - 1 - x % CELL.0)) & 1 != 0
}

fn painted(lines: &[String], scale: u32, col: [&[u8]; 2], pitch: usize) -> Vec<u8> {
    let (width, height) = size(scale);
    let bpp = col[0].len();
    let mut out = vec![0u8; pitch * height as usize];
    for y in 0..height / scale {
        let top = pitch * (y * scale) as usize;
        for x in 0..width / scale {
            let px = col[usize::from(lit(lines, x, y))];
            for i in 0..scale {
                let at = top + (x * scale + i) as usize * bpp;
                out[at..at + bpp].copy_from_slice(px);
            }
        }
        for i in 1..scale as usize {
            out.copy_within(top..top + pitch, top + i * pitch);
        }
    }
    out
}

struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    uploads: [(ID3D12Resource, *mut u8); UPLOADS],
    card: ID3D12Resource,
    turn: usize,
    fresh: bool,
    used: bool,
}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Self> {
        let col = colours(format)?;
        let (width, height) = size(scale);
        let pitch = (width * col[0].len() as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let mut uploads = Vec::with_capacity(UPLOADS);
        for _ in 0..UPLOADS {
            uploads.push(host.upload_buffer(bytes)?);
        }
        let uploads: [(ID3D12Resource, *mut u8); UPLOADS] = uploads.try_into().ok()?;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain default-heap buffer allocation.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut card,
                )
                .ok()?;
        }
        Some(Self {
            format,
            scale,
            pitch,
            uploads,
            card: card?,
            turn: 0,
            fresh: false,
            used: false,
        })
    }

    fn write(&mut self, lines: &[String]) {
        let Some(col) = colours(self.format) else {
            return;
        };
        let picture = painted(lines, self.scale, col, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: mapped upload buffer sized for `picture.len()`.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }
}

pub(super) struct Menu {
    values: Vec<String>,
    at: usize,
    held: [bool; 7],
    note: String,
    changed: bool,
    painted: Option<String>,
    buffers: Option<Buffers>,
    failed: bool,
}

impl Menu {
    pub(super) fn new() -> Self {
        let saved = settings_file()
            .map(|p| read_saved(&p))
            .unwrap_or_default();
        let values = ITEMS
            .iter()
            .map(|item| {
                if let Some(v) = saved.get(item.var) {
                    v.clone()
                } else if let Ok(v) = std::env::var(item.var) {
                    v
                } else {
                    item.values[0].0.to_owned()
                }
            })
            .collect();
        Self {
            values,
            at: 0,
            held: [false; 7],
            note: String::new(),
            changed: true,
            painted: None,
            buffers: None,
            failed: false,
        }
    }

    fn open() -> bool {
        crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed)
    }

    fn is_series_s(&self) -> bool {
        ITEMS
            .iter()
            .position(|i| i.var == CONSOLE)
            .is_some_and(|idx| self.values[idx] == "series-s")
    }

    fn hidden(&self, row: usize) -> bool {
        ITEMS.get(row).is_some_and(|item| {
            if self.is_series_s() {
                item.var == X_RES
            } else {
                item.var == S_RES
            }
        })
    }

    fn total_rows(&self) -> usize {
        ITEMS.len() + ACTIONS.len()
    }

    fn step_row(&mut self, dir: isize) {
        let total = self.total_rows();
        for _ in 0..total {
            self.at = (self.at as isize + dir).rem_euclid(total as isize) as usize;
            if !self.hidden(self.at) {
                break;
            }
        }
    }

    fn cycle_item(&mut self, dir: isize) {
        let Some(item) = ITEMS.get(self.at) else {
            return;
        };
        let cur = item
            .values
            .iter()
            .position(|(v, _)| *v == self.values[self.at])
            .unwrap_or(0);
        let next = (cur as isize + dir).rem_euclid(item.values.len() as isize) as usize;
        self.values[self.at] = item.values[next].0.to_owned();
        if item.var == FPS_LINE {
            fps_line_on().store(self.values[self.at] != "0", Ordering::Relaxed);
        }
        if item.live {
            self.note = "APPLIED LIVE".to_owned();
        } else if self.save() {
            self.note = "SAVED - RESTART TO APPLY".to_owned();
        } else {
            self.note = "SET VICTORY_MENU_FILE TO SAVE".to_owned();
        }
    }

    fn save(&self) -> bool {
        let Some(path) = settings_file() else {
            return false;
        };
        let mut text = String::from("# VIctory-AMD saved settings (edited via F1 menu or Play-AMD.cmd)\r\n");
        for (item, val) in ITEMS.iter().zip(&self.values) {
            text.push_str(item.var);
            text.push('=');
            text.push_str(val);
            text.push_str("\r\n");
        }
        std::fs::write(&path, text).is_ok()
    }

    fn reset_defaults(&mut self) {
        for (item, val) in ITEMS.iter().zip(&mut self.values) {
            *val = item.values[0].0.to_owned();
            if item.var == FPS_LINE {
                fps_line_on().store(*val != "0", Ordering::Relaxed);
            }
        }
        let _ = self.save();
        self.note = "RESET TO AMD DEFAULTS".to_owned();
    }

    fn run_action(&mut self, action: usize) {
        match action {
            0 => {
                let _ = self.save();
                match spawn_restart() {
                    Ok(()) => {
                        tracing::info!("F1 menu: saved settings and restarted launcher");
                        std::process::exit(0);
                    }
                    Err(e) => {
                        tracing::warn!(%e, "F1 menu: could not launch restart");
                        self.note = "SAVED - START VIA PLAY-AMD.CMD TO RESTART".to_owned();
                    }
                }
            }
            1 => {
                self.note = if self.save() {
                    "SAVED TO VICTORY-AMD-SETTINGS.TXT".to_owned()
                } else {
                    "NO SETTINGS FILE (START VIA PLAY-AMD.CMD)".to_owned()
                };
            }
            2 => self.reset_defaults(),
            _ => crate::SETTINGS_MENU_OPEN.store(false, Ordering::Relaxed),
        }
    }

    fn lines(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(LINES as usize);
        out.push(format!("{REPO:<42} ESC: CLOSE"));
        out.push("UP/DOWN: PICK   LEFT/RIGHT: CHANGE   ENTER: RUN".to_owned());
        out.push(String::new());
        for (idx, item) in ITEMS.iter().enumerate() {
            if self.hidden(idx) {
                continue;
            }
            let mark = if idx == self.at { '>' } else { ' ' };
            let val_label = item
                .values
                .iter()
                .find(|(v, _)| *v == self.values[idx])
                .map_or(self.values[idx].as_str(), |(_, l)| *l);
            out.push(format!("{mark} {:<29} < {:<18} >", item.label, val_label));
        }
        out.push(String::new());
        for (ai, label) in ACTIONS.iter().enumerate() {
            let row = ITEMS.len() + ai;
            let mark = if row == self.at { '>' } else { ' ' };
            out.push(format!("{mark} [ {label} ]"));
        }
        out.push(String::new());
        out.push(self.note.clone());
        out.push("GITHUB.COM/ELABORATECL/VICTORY-AMD-4K".to_owned());
        out
    }

    pub(super) fn frame(&mut self) {
        const KEYS: [u16; 7] = [VK_F1, VK_ESCAPE, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_RETURN];
        let is_focused = focused();
        let mut pressed = [false; 7];
        for (i, &vk) in KEYS.iter().enumerate() {
            // SAFETY: plain Win32 async key state poll.
            let down = is_focused && unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
            pressed[i] = down && !self.held[i];
            self.held[i] = down;
        }
        if pressed[0] {
            let now_open = !Self::open();
            crate::SETTINGS_MENU_OPEN.store(now_open, Ordering::Relaxed);
            if now_open && self.hidden(self.at) {
                self.step_row(1);
            }
            self.changed = true;
            return;
        }
        if !Self::open() {
            return;
        }
        if pressed[1] {
            crate::SETTINGS_MENU_OPEN.store(false, Ordering::Relaxed);
            self.changed = true;
            return;
        }
        if pressed[2] {
            self.step_row(-1);
            self.changed = true;
        } else if pressed[3] {
            self.step_row(1);
            self.changed = true;
        } else if pressed[4] {
            self.cycle_item(-1);
            self.changed = true;
        } else if pressed[5] {
            self.cycle_item(1);
            self.changed = true;
        } else if pressed[6] {
            if self.at >= ITEMS.len() {
                self.run_action(self.at - ITEMS.len());
            } else {
                self.cycle_item(1);
            }
            self.changed = true;
        }
    }

    /// Copies the settings overlay (or compact FPS counter when closed) onto `back`
    /// while `back` is in `D3D12_RESOURCE_STATE_COPY_DEST`.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        if self.failed {
            return;
        }
        let open = Self::open();
        let line = if open { None } else { fps_line() };
        if !open && line.is_none() {
            return;
        }
        let scale = (height / 540).max(1);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        if self.painted != line {
            self.painted = line.clone();
            self.changed = true;
        }
        let lines = if self.changed {
            Some(line.as_ref().map_or_else(|| self.lines(), |l| vec![l.clone()]))
        } else {
            None
        };
        let Some(buffers) = &mut self.buffers else {
            return;
        };
        if let Some(lines) = lines {
            self.changed = false;
            buffers.write(&lines);
        }
        let (w, h) = match &line {
            Some(l) => ((l.len() as u32 * CELL.0 + 2 * RIM) * scale, (CELL.1 + 2 * RIM) * scale),
            None => size(scale),
        };
        let (w, h) = (w.min(width), h.min(height));
        let (x, y) = if line.is_some() {
            (0, 0)
        } else {
            ((width - w) / 2, (height - h) / 2)
        };
        let cmd = &list.list;
        // SAFETY: open graphics command list and live buffers; region is clamped inside `back`.
        unsafe {
            if std::mem::take(&mut buffers.fresh) {
                if std::mem::replace(&mut buffers.used, true) {
                    cmd.ResourceBarrier(&[transition(
                        &buffers.card,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                cmd.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                cmd.ResourceBarrier(&[transition(
                    &buffers.card,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffers.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: size(scale).0,
                            Height: size(scale).1,
                            Depth: 1,
                            RowPitch: buffers.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: w,
                bottom: h,
                back: 1,
            };
            cmd.CopyTextureRegion(&to, x, y, 0, &from, Some(&part));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_hides_inactive_console_resolution_row() {
        let mut m = Menu::new();
        let x_idx = ITEMS.iter().position(|i| i.var == X_RES).unwrap();
        let s_idx = ITEMS.iter().position(|i| i.var == S_RES).unwrap();
        let c_idx = ITEMS.iter().position(|i| i.var == CONSOLE).unwrap();
        m.values[c_idx] = "series-x".to_owned();
        assert!(!m.hidden(x_idx));
        assert!(m.hidden(s_idx));
        assert_eq!(m.lines().len(), LINES as usize);
        m.values[c_idx] = "series-s".to_owned();
        assert!(m.hidden(x_idx));
        assert!(!m.hidden(s_idx));
        assert_eq!(m.lines().len(), LINES as usize);
    }
}
