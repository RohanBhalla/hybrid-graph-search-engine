//! In-memory inverted index over SPLADE weights (D11: 8-bit weights, D12: in memory).
//!
//! Layout (adapted from the pset2 engine):
//! - one posting list per term id; term ids index straight into `terms` (no lexicon lookup)
//! - postings in blocks of 128: doc id gaps as varbyte, weights as raw u8 (1 byte each)
//! - per block: last doc id, max weight, byte offset -> lets MaxScore / BMW skip work later
//! - per term: df, max weight
//!
//! Doc ids are row numbers in docs_1m.csr (0..n). Scores are sum(query weight * u8 weight) * scale.

use hgs_core::{Csr, Entry, TopK};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const BLOCK: usize = 128;
pub const END: u32 = u32::MAX;
const MAGIC: &[u8; 8] = b"HGSINV01";

#[derive(Clone, Copy, Default, Debug)]
pub struct TermMeta {
    pub df: u32,
    pub max_w: u8,
    pub first_block: u32,
    /// Index of this term's first posting in `weights`.
    pub post_off: u32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct BlockMeta {
    pub last: u32,
    pub max_w: u8,
    /// Where this block's varbyte gaps start in `docs`.
    pub doc_off: u32,
}

pub struct InvIndex {
    pub n_docs: u32,
    /// Real weight = u8 weight * scale.
    pub scale: f32,
    pub terms: Vec<TermMeta>,
    pub blocks: Vec<BlockMeta>,
    pub docs: Vec<u8>,
    pub weights: Vec<u8>,
}

/// Map a weight in (0, max] to 1..=255. Never 0, so no posting disappears.
pub fn quantize(w: f32, max: f32) -> u8 {
    (w / max * 255.0).round().clamp(1.0, 255.0) as u8
}

// varbyte coding, same as pset2: 7 bits per byte, top bit = "more bytes follow"
pub fn vb_encode(mut n: u32, out: &mut Vec<u8>) {
    while n >= 128 {
        out.push((n & 127) as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

#[inline]
pub fn vb_decode(buf: &[u8], pos: &mut usize) -> u32 {
    let (mut n, mut shift) = (0u32, 0);
    loop {
        let b = buf[*pos];
        *pos += 1;
        n |= ((b & 127) as u32) << shift;
        if b < 128 {
            return n;
        }
        shift += 7;
    }
}

impl InvIndex {
    pub fn build(docs: &Csr) -> Self {
        let max = docs.entries.iter().map(|e| e.weight).fold(0.0f32, f32::max);
        let ncol = docs.ncol;

        // 1. count postings per term, then lay lists out term after term
        let mut start = vec![0usize; ncol + 1];
        for e in &docs.entries {
            start[e.term as usize + 1] += 1;
        }
        for t in 0..ncol {
            start[t + 1] += start[t];
        }
        let nnz = start[ncol];

        // 2. fill (doc, weight). Rows are visited in order, so every list comes out sorted.
        let mut pdoc = vec![0u32; nnz];
        let mut weights = vec![0u8; nnz];
        let mut fill = start.clone();
        for d in 0..docs.nrow() {
            for e in docs.row(d) {
                let t = e.term as usize;
                pdoc[fill[t]] = d as u32;
                weights[fill[t]] = quantize(e.weight, max);
                fill[t] += 1;
            }
        }

        // 3. compress doc ids into blocks of 128 gaps; gaps continue across blocks
        let mut terms = vec![TermMeta::default(); ncol];
        let mut blocks = Vec::with_capacity(nnz / BLOCK + ncol);
        let mut bytes = Vec::with_capacity(nnz * 3 / 2);
        for t in 0..ncol {
            let (a, b) = (start[t], start[t + 1]);
            terms[t] = TermMeta {
                df: (b - a) as u32,
                max_w: weights[a..b].iter().copied().max().unwrap_or(0),
                first_block: blocks.len() as u32,
                post_off: a as u32,
            };
            let mut prev = 0u32;
            for s in (a..b).step_by(BLOCK) {
                let e = (s + BLOCK).min(b);
                let doc_off = bytes.len() as u32;
                for &d in &pdoc[s..e] {
                    vb_encode(d - prev, &mut bytes);
                    prev = d;
                }
                blocks.push(BlockMeta { last: pdoc[e - 1], max_w: *weights[s..e].iter().max().unwrap(), doc_off });
            }
        }
        assert!(bytes.len() < u32::MAX as usize && nnz < u32::MAX as usize);
        InvIndex { n_docs: docs.nrow() as u32, scale: max / 255.0, terms, blocks, docs: bytes, weights }
    }

    pub fn n_postings(&self) -> usize {
        self.weights.len()
    }

    /// Bytes the index takes in memory (and on disk, give or take the header).
    pub fn size_bytes(&self) -> usize {
        self.docs.len() + self.weights.len() + self.blocks.len() * 9 + self.terms.len() * 13
    }

    pub fn cursor(&self, term: u32) -> Cursor<'_> {
        Cursor::new(self, term)
    }

    /// Exhaustive document-at-a-time search: scores every doc that has any query term.
    /// Correctness baseline for MaxScore / BMW.
    pub fn search_exhaustive(&self, q: &[Entry], k: usize, stats: &mut hgs_core::QueryStats) -> Vec<(u32, f32)> {
        let mut cs: Vec<(Cursor, f32)> = q
            .iter()
            .filter(|e| (e.term as usize) < self.terms.len() && self.terms[e.term as usize].df > 0)
            .map(|e| (self.cursor(e.term), e.weight))
            .collect();
        let mut top = TopK::new(k);
        loop {
            let d = cs.iter().map(|c| c.0.doc()).min().unwrap_or(END);
            if d == END {
                break;
            }
            let mut s = 0.0f32;
            for (c, w) in cs.iter_mut() {
                if c.doc() == d {
                    s += *w * c.weight() as f32;
                    c.next();
                }
            }
            stats.docs_scored += 1;
            top.push(d, s * self.scale);
        }
        stats.postings_read += cs.iter().map(|c| c.0.postings_read).sum::<u64>();
        top.into_sorted()
    }

    // ---------- save / load ----------

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        for v in [self.n_docs as u64, self.terms.len() as u64, self.blocks.len() as u64, self.docs.len() as u64, self.weights.len() as u64] {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(&self.scale.to_le_bytes())?;
        for t in &self.terms {
            w.write_all(&t.df.to_le_bytes())?;
            w.write_all(&[t.max_w])?;
            w.write_all(&t.first_block.to_le_bytes())?;
            w.write_all(&t.post_off.to_le_bytes())?;
        }
        for b in &self.blocks {
            w.write_all(&b.last.to_le_bytes())?;
            w.write_all(&[b.max_w])?;
            w.write_all(&b.doc_off.to_le_bytes())?;
        }
        w.write_all(&self.docs)?;
        w.write_all(&self.weights)?;
        w.flush()
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not an HGS inverted index"));
        }
        let mut n = [0u64; 5];
        for v in n.iter_mut() {
            *v = u64::from_le_bytes(take::<8>(&mut r)?);
        }
        let scale = f32::from_le_bytes(take::<4>(&mut r)?);
        let mut terms = Vec::with_capacity(n[1] as usize);
        for _ in 0..n[1] {
            let b = take::<13>(&mut r)?;
            terms.push(TermMeta {
                df: u32::from_le_bytes(b[0..4].try_into().unwrap()),
                max_w: b[4],
                first_block: u32::from_le_bytes(b[5..9].try_into().unwrap()),
                post_off: u32::from_le_bytes(b[9..13].try_into().unwrap()),
            });
        }
        let mut blocks = Vec::with_capacity(n[2] as usize);
        for _ in 0..n[2] {
            let b = take::<9>(&mut r)?;
            blocks.push(BlockMeta {
                last: u32::from_le_bytes(b[0..4].try_into().unwrap()),
                max_w: b[4],
                doc_off: u32::from_le_bytes(b[5..9].try_into().unwrap()),
            });
        }
        let mut docs = vec![0u8; n[3] as usize];
        r.read_exact(&mut docs)?;
        let mut weights = vec![0u8; n[4] as usize];
        r.read_exact(&mut weights)?;
        Ok(InvIndex { n_docs: n[0] as u32, scale, terms, blocks, docs, weights })
    }
}

fn take<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

/// A position in one term's posting list. Decodes one block at a time, only when needed.
pub struct Cursor<'a> {
    idx: &'a InvIndex,
    term: TermMeta,
    n_blocks: usize,
    block: usize,
    docids: [u32; BLOCK],
    len: usize,
    decoded: bool,
    pos: usize,
    cur: u32,
    pub postings_read: u64,
}

impl<'a> Cursor<'a> {
    fn new(idx: &'a InvIndex, term: u32) -> Self {
        let t = idx.terms[term as usize];
        let mut c = Cursor {
            idx,
            term: t,
            n_blocks: (t.df as usize).div_ceil(BLOCK),
            block: 0,
            docids: [0; BLOCK],
            len: 0,
            decoded: false,
            pos: 0,
            cur: 0,
            postings_read: 0,
        };
        c.next_geq(0);
        c
    }

    /// Current doc id, or END when the list is used up.
    #[inline]
    pub fn doc(&self) -> u32 {
        self.cur
    }

    /// Weight of the current posting (u8; multiply by `scale` for the real value).
    #[inline]
    pub fn weight(&self) -> u8 {
        self.idx.weights[self.term.post_off as usize + self.block * BLOCK + self.pos]
    }

    pub fn max_w(&self) -> u8 {
        self.term.max_w
    }

    pub fn df(&self) -> u32 {
        self.term.df
    }

    #[inline]
    fn meta(&self, b: usize) -> &BlockMeta {
        &self.idx.blocks[self.term.first_block as usize + b]
    }

    /// Move to the next posting.
    #[inline]
    pub fn next(&mut self) -> u32 {
        if self.cur == END {
            return END;
        }
        if self.decoded && self.pos + 1 < self.len {
            self.pos += 1;
            self.cur = self.docids[self.pos];
            return self.cur;
        }
        self.next_geq(self.cur + 1)
    }

    /// Move to the first posting with doc id >= k (never moves backwards).
    pub fn next_geq(&mut self, k: u32) -> u32 {
        // skip whole blocks using only their last doc id, no decoding
        while self.block < self.n_blocks && self.meta(self.block).last < k {
            self.block += 1;
            self.decoded = false;
        }
        if self.block == self.n_blocks {
            self.cur = END;
            return END;
        }
        if !self.decoded {
            self.decode();
        }
        while self.docids[self.pos] < k {
            self.pos += 1;
        }
        self.cur = self.docids[self.pos];
        self.cur
    }

    fn decode(&mut self) {
        let b = self.block;
        let mut d = if b == 0 { 0 } else { self.meta(b - 1).last };
        let mut p = self.meta(b).doc_off as usize;
        self.len = (self.term.df as usize - b * BLOCK).min(BLOCK);
        for i in 0..self.len {
            d += vb_decode(&self.idx.docs, &mut p);
            self.docids[i] = d;
        }
        self.pos = 0;
        self.decoded = true;
        self.postings_read += self.len as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hgs_core::QueryStats;

    /// 600 docs, 5 terms, so some lists span several blocks.
    fn toy() -> Csr {
        let mut indptr = vec![0];
        let mut entries = vec![];
        for d in 0..600u32 {
            for t in 0..5u32 {
                if (d * 7 + t * 13) % (t + 2) == 0 {
                    entries.push(Entry { term: t, weight: 0.1 + ((d + t) % 30) as f32 / 10.0 });
                }
            }
            indptr.push(entries.len());
        }
        Csr { ncol: 5, indptr, entries }
    }

    fn brute(docs: &Csr, q: &[Entry], scale_to_u8: f32) -> Vec<(u32, f32)> {
        let mut s: Vec<(u32, f32)> = (0..docs.nrow())
            .map(|d| {
                let v: f32 = docs.row(d).iter().map(|e| {
                    q.iter().filter(|x| x.term == e.term).map(|x| x.weight * quantize(e.weight, scale_to_u8) as f32).sum::<f32>()
                }).sum();
                (d as u32, v)
            })
            .filter(|x| x.1 > 0.0)
            .collect();
        s.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        s
    }

    #[test]
    fn varbyte_round_trip() {
        let mut buf = vec![];
        for n in [0, 127, 128, 16383, 16384, u32::MAX] {
            vb_encode(n, &mut buf);
        }
        let mut p = 0;
        for n in [0, 127, 128, 16383, 16384, u32::MAX] {
            assert_eq!(vb_decode(&buf, &mut p), n);
        }
    }

    #[test]
    fn cursors_walk_every_posting() {
        let docs = toy();
        let idx = InvIndex::build(&docs);
        for t in 0..5u32 {
            let want: Vec<u32> = (0..docs.nrow() as u32).filter(|&d| docs.row(d as usize).iter().any(|e| e.term == t)).collect();
            let mut c = idx.cursor(t);
            let mut got = vec![];
            while c.doc() != END {
                got.push(c.doc());
                c.next();
            }
            assert_eq!(got, want, "term {t}");
            // next_geq lands on the first doc >= k
            let mut c = idx.cursor(t);
            for k in [0, 5, 130, 131, 300, 599] {
                let exp = want.iter().copied().find(|&d| d >= k).unwrap_or(END);
                assert_eq!(c.next_geq(k), exp);
            }
        }
    }

    #[test]
    fn exhaustive_matches_brute_force() {
        let docs = toy();
        let idx = InvIndex::build(&docs);
        let max = docs.entries.iter().map(|e| e.weight).fold(0.0f32, f32::max);
        let q = vec![Entry { term: 0, weight: 1.5 }, Entry { term: 2, weight: 0.7 }, Entry { term: 4, weight: 2.0 }];
        let got = idx.search_exhaustive(&q, 20, &mut QueryStats::default());
        let want = brute(&docs, &q, max);
        for (g, w) in got.iter().zip(&want) {
            assert!((g.1 - w.1 * idx.scale).abs() < 1e-4, "{g:?} vs {w:?}");
        }
        assert_eq!(got.len(), 20);
    }

    #[test]
    fn save_load_round_trip() {
        let idx = InvIndex::build(&toy());
        let p = std::env::temp_dir().join("hgs_invidx_test.bin");
        idx.save(&p).unwrap();
        let idx2 = InvIndex::load(&p).unwrap();
        assert_eq!(idx.docs, idx2.docs);
        assert_eq!(idx.weights, idx2.weights);
        assert_eq!(idx.blocks.len(), idx2.blocks.len());
        assert_eq!(idx.scale, idx2.scale);
    }
}
