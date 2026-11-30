//! Replay opt-in DirectStorage captures: dsbench <directory> [--threads N].
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};
use victory_formats::bcpack::{self, Tables};

#[derive(Clone)]
struct Item {
    file: String,
    zlib: bool,
    bc: u8,
    intermediate: usize,
    destination: usize,
    written: usize,
    hash: u64,
}
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
fn parse(line: &str) -> Result<Item, String> {
    let v: Vec<_> = line.split(',').collect();
    if v.len() != 7 {
        return Err(format!("invalid index row: {line}"));
    }
    if v[0].contains(['/', '\\']) || !v[0].ends_with(".bin") {
        return Err("invalid filename".into());
    }
    let num = |i: usize| {
        v[i].parse::<usize>()
            .map_err(|e| format!("invalid field {}: {e}", v[i]))
    };
    let z = num(1)?;
    let bc = num(2)?;
    if z > 1 || bc > 15 || (z == 0 && bc == 0) {
        return Err("invalid format".into());
    }
    Ok(Item {
        file: v[0].into(),
        zlib: z == 1,
        bc: bc as u8,
        intermediate: num(3)?,
        destination: num(4)?,
        written: num(5)?,
        hash: u64::from_str_radix(v[6], 16).map_err(|e| e.to_string())?,
    })
}
fn inflate(src: &[u8], out: &mut [u8]) -> Result<usize, String> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let len = out.len();
    let mut scratch = [0u8; 1];
    let dest = if len == 0 { &mut scratch[..] } else { out };
    let (mut ip, mut op) = (0, 0);
    loop {
        match state.decompress(&src[ip..], &mut dest[op..], zlib_rs::InflateFlush::NoFlush) {
            Ok(zlib_rs::Status::StreamEnd) if state.total_out() as usize <= len => {
                return Ok(state.total_out() as usize);
            }
            Ok(zlib_rs::Status::Ok) => {
                let ni = state.total_in() as usize;
                let no = state.total_out() as usize;
                if (ni, no) == (ip, op) {
                    return Err("zlib made no progress".into());
                }
                ip = ni;
                op = no;
            }
            other => return Err(format!("zlib: {other:?}")),
        }
    }
}
fn replay(item: &Item, source: &[u8], tables: &Tables) -> Result<Vec<u8>, String> {
    let mut output = vec![0; item.destination];
    let written = if item.bc != 0 {
        let packed;
        let input = if item.zlib {
            packed = {
                let mut b = vec![0; item.intermediate];
                let n = inflate(source, &mut b)?;
                b.truncate(n);
                b
            };
            &packed[..]
        } else {
            source
        };
        bcpack::decode(item.bc, input, &mut output, tables).map_err(|e| e.to_string())?;
        output.len()
    } else {
        inflate(source, &mut output)?
    };
    output.truncate(written);
    Ok(output)
}
struct ResultRow {
    key: String,
    input: usize,
    output: usize,
    us: f64,
}
fn run(dir: &Path, threads: usize) -> Result<(), String> {
    let text = std::fs::read_to_string(dir.join("index.csv")).map_err(|e| e.to_string())?;
    let mut lines = text.lines();
    if lines.next() != Some("file,zlib,bc,intermediate_size,destination_size,written,fnv1a64") {
        return Err("unsupported index header".into());
    }
    let items: Vec<Item> = lines.map(parse).collect::<Result<_, _>>()?;
    let inputs: Vec<Vec<u8>> = items
        .iter()
        .map(|i| std::fs::read(dir.join(&i.file)).map_err(|e| format!("{}: {e}", i.file)))
        .collect::<Result<_, _>>()?;
    let tables = Tables::builtin().map_err(|e| e.to_string())?;
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    let wall = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    if n >= items.len() {
                        break;
                    }
                    let item = &items[n];
                    let started = Instant::now();
                    let decoded = replay(item, &inputs[n], &tables);
                    let us = started.elapsed().as_secs_f64() * 1e6;
                    let row = decoded.and_then(|out| {
                        if out.len() != item.written || hash(&out) != item.hash {
                            return Err(format!("{}: output length or hash mismatch", item.file));
                        }
                        let key = match (item.zlib, item.bc) {
                            (true, 0) => "zlib".into(),
                            (true, bc) => format!("zlib+bcpack_{bc}"),
                            (false, bc) => format!("bcpack_{bc}"),
                        };
                        Ok(ResultRow {
                            key,
                            input: inputs[n].len(),
                            output: out.len(),
                            us,
                        })
                    });
                    results.lock().unwrap().push(row);
                }
            });
        }
    });
    let elapsed = wall.elapsed();
    let mut groups: BTreeMap<String, Vec<ResultRow>> = BTreeMap::new();
    for r in results.into_inner().unwrap() {
        let r = r?;
        groups.entry(r.key.clone()).or_default().push(r);
    }
    println!(
        "{} items, {threads} threads, wall {:.3} ms",
        items.len(),
        elapsed.as_secs_f64() * 1000.0
    );
    println!("format items input_MB output_MB total_ms output_MB/s p50_us p95_us max_us");
    for (key, rows) in groups {
        let input: usize = rows.iter().map(|r| r.input).sum();
        let output: usize = rows.iter().map(|r| r.output).sum();
        let mut times: Vec<f64> = rows.iter().map(|r| r.us).collect();
        times.sort_by(f64::total_cmp);
        let total: f64 = times.iter().sum();
        let percentile = |p: usize| times[(times.len() * p).div_ceil(100).saturating_sub(1)];
        println!(
            "{key} {} {:.3} {:.3} {:.3} {:.2} {:.1} {:.1} {:.1}",
            rows.len(),
            input as f64 / 1e6,
            output as f64 / 1e6,
            total / 1000.0,
            if total > 0.0 {
                output as f64 / total
            } else {
                0.0
            },
            percentile(50),
            percentile(95),
            times[times.len() - 1]
        );
    }
    Ok(())
}
fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let parsed = (|| -> Result<(PathBuf, usize), String> {
        if args.len() != 1 && args.len() != 3 {
            return Err("usage: dsbench <dumpdir> [--threads N]".into());
        }
        let threads = if args.len() == 3 && args[1] == "--threads" {
            args[2]
                .to_str()
                .ok_or("invalid thread count")?
                .parse::<usize>()
                .map_err(|e| e.to_string())?
        } else if args.len() == 1 {
            1
        } else {
            return Err("usage: dsbench <dumpdir> [--threads N]".into());
        };
        if threads == 0 {
            return Err("threads must be positive".into());
        }
        Ok((PathBuf::from(&args[0]), threads))
    })();
    if let Err(e) = parsed.and_then(|(dir, threads)| run(&dir, threads)) {
        eprintln!("dsbench: {e}");
        std::process::exit(1);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zlib_replay_and_hash() {
        let plain = b"synthetic DirectStorage replay sample";
        let mut packed = vec![0; zlib_rs::compress_bound(plain.len())];
        let (compressed, status) =
            zlib_rs::compress_slice(&mut packed, plain, zlib_rs::DeflateConfig::new(6));
        assert_eq!(status, zlib_rs::ReturnCode::Ok);
        let packed = compressed.to_vec();
        let item = parse(
            &format!(
                "0000000000000000.bin,1,0,0,{},{} ,{:016x}",
                plain.len() + 5,
                plain.len(),
                hash(plain)
            )
            .replace(" ,", ","),
        )
        .unwrap();
        let out = replay(&item, &packed, &Tables::builtin().unwrap()).unwrap();
        assert_eq!(out, plain);
        assert_eq!(hash(&out), item.hash);
    }
}
