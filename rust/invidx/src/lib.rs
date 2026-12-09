//! In-memory inverted index over SPLADE weights (D11: 8-bit weights, D12: in memory).
//!
//! Layout (adapted from the pset2 engine):
//! - one posting list per term id; term ids index straight into `terms` (no lexicon lookup)
//! - postings in blocks of 128: doc id gaps as varbyte, weights as raw u8 (1 byte each)
//! - per block: last doc id, max weight, byte offset -> lets MaxScore / BMW skip work later
//! - per term: df, max weight
//!
//! Doc ids are row numbers in docs_1m.csr (0..n). Scores are sum(query weight * u8 weight) * scale.

use hgs_core::{Csr, Entry, QueryStats, TopK};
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

    /// Open a cursor for every query term that has postings: (cursor, query weight, upper bound).
    /// Scores inside the search loops are unscaled (query weight * u8 weight); `finish` scales them.
    fn open(&self, q: &[Entry]) -> Vec<(Cursor<'_>, f32, f32)> {
        q.iter()
            .filter(|e| (e.term as usize) < self.terms.len() && self.terms[e.term as usize].df > 0)
            .map(|e| {
                let c = self.cursor(e.term);
                let ub = e.weight * c.max_w() as f32 * (1.0 + 1e-6); // tiny margin for float rounding
                (c, e.weight, ub)
            })
            .collect()
    }

    fn finish(&self, top: TopK, cs: &[(Cursor, f32, f32)], stats: &mut QueryStats) -> Vec<(u32, f32)> {
        stats.postings_read += cs.iter().map(|c| c.0.postings_read).sum::<u64>();
        top.into_sorted().into_iter().map(|(d, s)| (d, s * self.scale)).collect()
    }

    /// Exhaustive document-at-a-time search: scores every doc that has any query term.
    /// Correctness baseline for MaxScore / BMW.
    pub fn search_exhaustive(&self, q: &[Entry], k: usize, stats: &mut QueryStats) -> Vec<(u32, f32)> {
        let mut cs = self.open(q);
        let mut top = TopK::new(k);
        loop {
            let d = cs.iter().map(|c| c.0.doc()).min().unwrap_or(END);
            if d == END {
                break;
            }
            let mut s = 0.0f32;
            for (c, w, _) in cs.iter_mut() {
                if c.doc() == d {
                    s += *w * c.weight() as f32;
                    c.next();
                }
            }
            stats.docs_scored += 1;
            top.push(d, s);
        }
        self.finish(top, &cs, stats)
    }

    /// MaxScore (Turtle & Flood). Lists sorted by upper bound; the low-bound prefix whose bounds
    /// sum to <= threshold is "non-essential": a doc found only there cannot enter the top k,
    /// so candidates come from the essential lists only. Safe: same top k as exhaustive.
    pub fn search_maxscore(&self, q: &[Entry], k: usize, stats: &mut QueryStats) -> Vec<(u32, f32)> {
        let mut cs = self.open(q);
        cs.sort_by(|a, b| a.2.total_cmp(&b.2));
        let n = cs.len();
        let mut prefix = vec![0.0f32; n + 1];
        for i in 0..n {
            prefix[i + 1] = prefix[i] + cs[i].2;
        }
        let mut top = TopK::new(k);
        let mut pivot = 0; // lists [0, pivot) are non-essential
        loop {
            let theta = top.threshold();
            while pivot < n && prefix[pivot + 1] <= theta {
                pivot += 1;
            }
            if pivot == n {
                break;
            }
            let d = cs[pivot..].iter().map(|c| c.0.doc()).min().unwrap();
            if d == END {
                break;
            }
            let mut s = 0.0f32;
            for (c, w, _) in cs[pivot..].iter_mut() {
                if c.doc() == d {
                    s += *w * c.weight() as f32;
                    c.next();
                }
            }
            // non-essential lists, highest bound first; stop once d cannot make it
            for i in (0..pivot).rev() {
                if s + prefix[i + 1] <= theta {
                    break;
                }
                if cs[i].0.next_geq(d) == d {
                    s += cs[i].1 * cs[i].0.weight() as f32;
                }
            }
            stats.docs_scored += 1;
            top.push(d, s);
        }
        self.finish(top, &cs, stats)
    }

    /// Block-Max WAND (Ding & Suel). WAND picks a pivot doc from list-wide bounds, then the
    /// per-block maxima at that doc either confirm it is worth scoring or let every list jump
    /// past the current blocks. Safe: same top k as exhaustive.
    pub fn search_bmw(&self, q: &[Entry], k: usize, stats: &mut QueryStats) -> Vec<(u32, f32)> {
        let mut cs = self.open(q);
        let n = cs.len();
        let mut top = TopK::new(k);
        loop {
            cs.sort_by_key(|c| c.0.doc()); // nearly sorted each round, so this is cheap
            let theta = top.threshold();

            // pivot: first list where the bounds of all lists up to it exceed theta
            let mut acc = 0.0f32;
            let mut pivot = None;
            for i in 0..n {
                if cs[i].0.doc() == END {
                    break;
                }
                acc += cs[i].2;
                if acc > theta {
                    pivot = Some(i);
                    break;
                }
            }
            let Some(mut p) = pivot else { break };
            let pd = cs[p].0.doc();
            while p + 1 < n && cs[p + 1].0.doc() == pd {
                p += 1;
            }

            // block-max bound at pd, and the first doc past any of these blocks
            let mut bsum = 0.0f32;
            let mut next_d = if p + 1 < n { cs[p + 1].0.doc() } else { END };
            for c in cs[..=p].iter_mut() {
                let (m, last) = c.0.shallow(pd);
                bsum += c.1 * m as f32;
                next_d = next_d.min(last.saturating_add(1));
            }

            if bsum > theta {
                if cs[0].0.doc() == pd {
                    let mut s = 0.0f32;
                    for c in cs[..=p].iter_mut() {
                        s += c.1 * c.0.weight() as f32;
                        c.0.next();
                    }
                    stats.docs_scored += 1;
                    top.push(pd, s);
                } else {
                    // no doc before pd can beat theta: move every list still behind it up to pd
                    for c in cs[..p].iter_mut() {
                        if c.0.doc() < pd {
                            c.0.next_geq(pd);
                        }
                    }
                }
            } else {
                // nothing in [pd, next_d) can beat theta (and nothing before pd can either):
                // every list up to the pivot jumps to next_d
                for c in cs[..=p].iter_mut() {
                    if c.0.doc() < next_d {
                        c.0.next_geq(next_d);
                    }
                }
            }
        }
        self.finish(top, &cs, stats)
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
    /// Block pointer for BMW's block-max checks; moves ahead without decoding.
    sblock: usize,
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
            sblock: 0,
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

    /// (max weight, last doc id) of the block that holds the first doc >= d, without decoding it.
    /// (0, END) if the list has no doc >= d.
    pub fn shallow(&mut self, d: u32) -> (u8, u32) {
        self.sblock = self.sblock.max(self.block);
        while self.sblock < self.n_blocks && self.meta(self.sblock).last < d {
            self.sblock += 1;
        }
        if self.sblock == self.n_blocks {
            (0, END)
        } else {
            let m = self.meta(self.sblock);
            (m.max_w, m.last)
        }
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

    /// Bigger random index (many blocks per list, uneven block maxima) for the safe-method checks.
    fn random_docs(n: u32, terms: u32, seed: u64) -> Csr {
        let mut x = seed;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut indptr = vec![0];
        let mut entries = vec![];
        for _ in 0..n {
            for t in 0..terms {
                if rnd() % (t as u64 + 2) == 0 {
                    entries.push(Entry { term: t, weight: 0.01 + (rnd() % 1000) as f32 / 300.0 });
                }
            }
            indptr.push(entries.len());
        }
        Csr { ncol: terms as usize, indptr, entries }
    }

    #[test]
    fn maxscore_and_bmw_match_exhaustive() {
        let docs = random_docs(20_000, 12, 42);
        let idx = InvIndex::build(&docs);
        let queries: Vec<Vec<Entry>> = vec![
            (0..12).map(|t| Entry { term: t, weight: 0.2 + t as f32 * 0.3 }).collect(),
            vec![Entry { term: 0, weight: 3.0 }, Entry { term: 11, weight: 0.1 }],
            vec![Entry { term: 5, weight: 1.0 }],
            (0..12).step_by(3).map(|t| Entry { term: t, weight: 1.0 }).collect(),
        ];
        for q in &queries {
            for k in [1, 10, 100, 1000] {
                let ex = idx.search_exhaustive(q, k, &mut QueryStats::default());
                for (name, got) in [
                    ("maxscore", idx.search_maxscore(q, k, &mut QueryStats::default())),
                    ("bmw", idx.search_bmw(q, k, &mut QueryStats::default())),
                ] {
                    assert_eq!(got.len(), ex.len(), "{name} k={k}");
                    for (g, e) in got.iter().zip(&ex) {
                        assert!((g.1 - e.1).abs() <= 1e-4 * e.1.max(1.0), "{name} k={k}: {g:?} vs {e:?}");
                    }
                }
            }
        }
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
