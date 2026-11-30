//! Runs the payload portion of the byte schedule across up to 16 lanes.

use std::arch::x86_64::*;

use super::{
    Error, LOW, Lane, ROUND_BYTES, SLOT_OFFSET_MASK, SLOT_PAGE_BITS, SLOT_PAGE_SIZE, Schedule,
    Slots,
};

const EMPTY: i32 = -1;
const BYTE_BITS: u64 = 0x0101_0101_0101_0101;

#[derive(Clone, Copy)]
struct Group {
    state: __m256i,
    left: __m256i,
    latch: __m256i,
    model: __m256i,
}

// The caller checks both CPU features. N is 12 or 16, and PER is 1 or 2.
#[target_feature(enable = "avx2,bmi2")]
pub(super) fn decode<const N: usize, const PER: usize>(
    slots: &Slots,
    widths: &[u8],
    mut src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    let mut lanes = [Lane::default(); 16];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let mut pos = Schedule::default();
    let end = records.len() / N;
    while pos.symbol < end {
        if src.len() >= ROUND_BYTES && lanes[..N].iter().all(|l| l.phase == 3) {
            run_payload::<N, PER>(slots, &mut src, records, &mut lanes, &mut pos)?;
            if pos.symbol == end {
                break;
            }
        }
        pos.scalar_round(
            &mut lanes[..N],
            PER,
            |_| {
                let (&byte, rest) = src.split_first()?;
                src = rest;
                Some(byte)
            },
            records,
            |lane| lane.step_fast(slots),
        )?;
    }
    Ok(())
}

#[target_feature(enable = "avx2,bmi2")]
fn run_payload<const N: usize, const PER: usize>(
    slots: &Slots,
    src: &mut &[u8],
    records: &mut [u8],
    lanes: &mut [Lane; 16],
    pos: &mut Schedule,
) -> Result<(), Error> {
    let full = (1 << N) - 1;
    let mut a = Group::load(&lanes[..8]);
    let mut b = Group::load(&lanes[8..]);
    let mut stalled = !full;
    let mut pending = 0;
    let mut syms = [0; 16];
    let mut row = [0; 16];
    let at = pos.symbol / PER * N * PER + pos.symbol % PER;
    for (j, lane) in lanes[..N].iter().enumerate() {
        if lane.stalled {
            stalled |= 1 << j;
        }
        if let Some(sym) = lane.out {
            pending |= 1 << j;
            syms[j] = sym;
        }
        row[j] = records[at + j * PER];
    }
    let mut syms = bytes_vector(syms);
    let mut row = bytes_vector(row);
    let end = records.len() / N;
    let pages = slots.pages.as_ptr().cast::<i32>();
    let entries = slots.entries.as_ptr().cast::<i32>();
    while pos.symbol < end {
        let Some(input) = src.first_chunk::<ROUND_BYTES>() else {
            break;
        };
        let active = lane_mask(!stalled);
        let active_a = _mm256_cvtepi8_epi32(active);
        let active_b = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(active));
        let next_a = a.normalize(active_a);
        let next_b = b.normalize(active_b);
        if movemask(_mm256_or_si256(next_a.finish, next_b.finish)) != 0 {
            break;
        }

        // SAFETY: model is below MODELS, and the page table maps each slot
        // to an initialized entry. Only valid, allocated entries are gathered.
        let (state_a, sym_a) = unsafe { next_a.decode(a.model, pages, entries) };
        // SAFETY: same table and model invariants as for the first group.
        let (state_b, sym_b) = unsafe { next_b.decode(b.model, pages, entries) };

        let decoded = movemask(next_a.decode) | (movemask(next_b.decode) << 8);
        syms = _mm_blendv_epi8(syms, pack_symbols(sym_a, sym_b), lane_mask(decoded));
        pending |= decoded;
        let waiting = pending & pos.done;
        let need = (movemask(next_a.need) | (movemask(next_b.need) << 8)) & full;
        let want = need & !waiting;
        // The schedule serves at most eight lanes, lowest lane index first.
        let served = _pdep_u32(255, want);
        stalled = !full | waiting | (want & !served);
        let delivered = pending & !stalled;
        pending &= !delivered;
        row = _mm_blendv_epi8(row, syms, lane_mask(delivered));
        pos.done |= delivered;

        let input = u64::from_le_bytes(*input);
        let lower = served & 255;
        let consumed = served.count_ones();
        a.left = next_a.left;
        b.left = next_b.left;
        a.state = state_a;
        b.state = state_b;
        a.latch = put_bytes(input, lower, next_a.latch);
        b.latch = put_bytes(
            input.wrapping_shr(8 * lower.count_ones()),
            served >> 8,
            next_b.latch,
        );
        *src = &src[consumed as usize..];

        if pos.done == full {
            store_row::<N, PER>(row, records, pos.symbol);
            pos.symbol += 1;
            pos.done = 0;
        }
        pos.check_progress(consumed != 0 || delivered != 0)?;
    }
    if pos.symbol < end {
        a.store(&mut lanes[..8]);
        b.store(&mut lanes[8..]);
        let at = pos.symbol / PER * N * PER + pos.symbol % PER;
        let row = vector_bytes(row);
        let syms = vector_bytes(syms);
        for (j, lane) in lanes[..N].iter_mut().enumerate() {
            let bit = 1 << j;
            lane.need = lane.left != 0 && lane.latch.is_none();
            lane.stalled = stalled & bit != 0;
            lane.out = (pending & bit != 0).then_some(syms[j]);
            if pos.done & bit != 0 {
                records[at + j * PER] = row[j];
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Normalized {
    state: __m256i,
    latch: __m256i,
    left: __m256i,
    decode: __m256i,
    need: __m256i,
    finish: __m256i,
}

impl Group {
    #[target_feature(enable = "avx2,bmi2")]
    fn load(lanes: &[Lane]) -> Self {
        let get = |f: fn(&Lane) -> i32| std::array::from_fn(|j| f(&lanes[j]));
        Self {
            state: ints_vector(get(|l| l.x as i32)),
            left: ints_vector(get(|l| l.left as i32)),
            latch: ints_vector(get(|l| l.latch.map_or(EMPTY, i32::from))),
            model: ints_vector(get(|l| i32::from(l.model) << (16 - SLOT_PAGE_BITS))),
        }
    }

    #[target_feature(enable = "avx2,bmi2")]
    fn store(self, lanes: &mut [Lane]) {
        let state = vector_ints(self.state);
        let left = vector_ints(self.left);
        let latch = vector_ints(self.latch);
        for (j, lane) in lanes.iter_mut().enumerate() {
            lane.x = state[j] as u32;
            lane.left = left[j] as u32;
            lane.latch = (latch[j] != EMPTY).then_some(latch[j] as u8);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,bmi2")]
    fn normalize(self, active: __m256i) -> Normalized {
        let zero = _mm256_setzero_si256();
        let low = _mm256_set1_epi32(LOW as i32);
        let small = _mm256_cmpeq_epi32(_mm256_srli_epi32::<24>(self.state), zero);
        let has_byte = _mm256_cmpgt_epi32(self.latch, _mm256_set1_epi32(EMPTY));
        let read = _mm256_and_si256(_mm256_and_si256(small, has_byte), active);
        let filled = _mm256_or_si256(_mm256_slli_epi32::<8>(self.state), self.latch);
        let state = _mm256_blendv_epi8(self.state, filled, read);
        let left = _mm256_add_epi32(self.left, read);
        let latch = _mm256_or_si256(self.latch, read);
        let no_decode = _mm256_cmpeq_epi32(_mm256_max_epu32(state, low), low);
        let decode = _mm256_andnot_si256(no_decode, active);
        let empty = _mm256_cmpeq_epi32(left, zero);
        let finish = _mm256_and_si256(_mm256_and_si256(no_decode, empty), active);
        let need = _mm256_andnot_si256(empty, _mm256_srai_epi32::<31>(latch));
        Normalized {
            state,
            latch,
            left,
            decode,
            need,
            finish,
        }
    }
}

impl Normalized {
    #[inline]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn decode(
        self,
        model: __m256i,
        pages: *const i32,
        entries: *const i32,
    ) -> (__m256i, __m256i) {
        let slot = _mm256_and_si256(self.state, _mm256_set1_epi32(0xffff));
        let page_idx = _mm256_or_si256(model, _mm256_srli_epi32::<{ SLOT_PAGE_BITS as i32 }>(slot));
        // SAFETY: the caller supplies valid bases and model offsets. All slots are 16-bit.
        let page = unsafe { _mm256_i32gather_epi32::<4>(pages, page_idx) };
        let mixed = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<8>(page));
        let low = _mm256_and_si256(slot, _mm256_set1_epi32(SLOT_PAGE_SIZE as i32 - 1));
        let subslot = _mm256_and_si256(mixed, low);
        let offset = _mm256_and_si256(page, _mm256_set1_epi32(SLOT_OFFSET_MASK as i32));
        let entry_idx = _mm256_add_epi32(offset, subslot);
        // SAFETY: the directory contains only in-range offsets into the entry array.
        let desc = unsafe { _mm256_i32gather_epi32::<4>(entries, entry_idx) };
        let f = _mm256_and_si256(desc, _mm256_set1_epi32(0xffff));
        let delta = _mm256_srai_epi32::<24>(desc);
        let relative = _mm256_add_epi32(delta, _mm256_and_si256(f, _mm256_srai_epi32::<31>(delta)));
        let absolute = _mm256_sub_epi32(slot, _mm256_srli_epi32::<16>(desc));
        let remainder = _mm256_blendv_epi8(absolute, relative, mixed);
        let slot_sym = _mm256_and_si256(_mm256_srli_epi32::<16>(desc), _mm256_set1_epi32(255));
        let sym = _mm256_or_si256(
            _mm256_srli_epi32::<24>(page),
            _mm256_and_si256(slot_sym, mixed),
        );
        let product = _mm256_mullo_epi32(_mm256_srli_epi32::<16>(self.state), f);
        let next = _mm256_add_epi32(product, remainder);
        (_mm256_blendv_epi8(self.state, next, self.decode), sym)
    }
}

#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn put_bytes(input: u64, mask: u32, old: __m256i) -> __m256i {
    let mask = _pdep_u64(u64::from(mask), BYTE_BITS).wrapping_mul(255);
    let bytes = _mm_cvtsi64_si128(_pdep_u64(input, mask) as i64);
    let mask = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(mask as i64));
    _mm256_blendv_epi8(old, _mm256_cvtepu8_epi32(bytes), mask)
}

#[inline]
#[target_feature(enable = "avx2")]
fn movemask(v: __m256i) -> u32 {
    _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u32
}

#[inline]
#[target_feature(enable = "avx2")]
fn lane_mask(mask: u32) -> __m128i {
    let masks = _mm_set1_epi16(mask as i16);
    let shuffle = _mm_set_epi64x(0x0101_0101_0101_0101, 0);
    let bits = _mm_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(masks, shuffle), bits), bits)
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack_symbols(a: __m256i, b: __m256i) -> __m128i {
    let half = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(a, b));
    _mm_packus_epi16(
        _mm256_castsi256_si128(half),
        _mm256_extracti128_si256::<1>(half),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_row<const N: usize, const PER: usize>(row: __m128i, records: &mut [u8], symbol: usize) {
    if PER == 1 {
        let at = symbol * N;
        records[at..at + N].copy_from_slice(&vector_bytes(row)[..N]);
    } else {
        let at = symbol / 2 * N * 2;
        let out = &mut records[at..at + N * 2];
        let z = _mm_setzero_si128();
        if symbol.is_multiple_of(2) {
            out[..16].copy_from_slice(&vector_bytes(_mm_unpacklo_epi8(row, z)));
            out[16..].copy_from_slice(&vector_bytes(_mm_unpackhi_epi8(row, z))[..N * 2 - 16]);
        } else {
            let even = _mm_set1_epi16(255);
            let (lo, hi) = out.split_at_mut(16);
            let old = bytes_vector(lo.try_into().unwrap());
            let lo_out = _mm_or_si128(_mm_and_si128(old, even), _mm_unpacklo_epi8(z, row));
            lo.copy_from_slice(&vector_bytes(lo_out));
            // BC3 and BC5 have only four lanes in the second half.
            let mut old = [0; 16];
            old[..hi.len()].copy_from_slice(hi);
            let hi_out = _mm_or_si128(
                _mm_and_si128(bytes_vector(old), even),
                _mm_unpackhi_epi8(z, row),
            );
            hi.copy_from_slice(&vector_bytes(hi_out)[..hi.len()]);
        }
    }
}

#[inline]
fn bytes_vector(bytes: [u8; 16]) -> __m128i {
    // SAFETY: both types are 16 bytes and all bit patterns are valid.
    unsafe { std::mem::transmute(bytes) }
}

#[inline]
fn vector_bytes(v: __m128i) -> [u8; 16] {
    // SAFETY: both types are 16 bytes and all bit patterns are valid.
    unsafe { std::mem::transmute(v) }
}

#[inline]
fn ints_vector(ints: [i32; 8]) -> __m256i {
    // SAFETY: both types are 32 bytes and all bit patterns are valid.
    unsafe { std::mem::transmute(ints) }
}

#[inline]
fn vector_ints(v: __m256i) -> [i32; 8] {
    // SAFETY: both types are 32 bytes and all bit patterns are valid.
    unsafe { std::mem::transmute(v) }
}
