// This is our inverted index over the SPLADE weights and it lives fully in memory
// It stores each weight in 8 bits to save space
//
// The layout is adapted from the pset2 search engine
// There is one posting list for each word id, and the word id points straight at its list so there is no lexicon lookup
// Postings are stored in blocks of 128 with the doc id gaps in varbyte and each weight in one byte
// Each block keeps its last doc id, its largest weight and where it starts, which lets MaxScore and BMW skip work
// Each word keeps how many documents it is in and its largest weight
//
// Doc ids are the row numbers in the document file
// A score is the sum of the query weight times the stored one byte weight, multiplied by the scale

use hgs_core::{Csr, Entry, QueryStats, TopK};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

// How many postings go in each block
pub const BLOCK: usize = 128;
// The doc id a cursor shows once its list is used up
pub const END: u32 = u32::MAX;
// The first bytes of an index file so we can tell it is ours
const MAGIC: &[u8; 8] = b"HGSINV01";

// What we keep for each word, which is how many documents it is in, its largest weight and where its list starts
#[derive(Clone, Copy, Default, Debug)]
pub struct TermMeta {
    pub df: u32,
    pub max_w: u8,
    pub first_block: u32,
    // Where this word's first posting sits in the weights list
    pub post_off: u32,
}

// What we keep for each block, which is its last doc id, its largest weight and where it starts
#[derive(Clone, Copy, Default, Debug)]
pub struct BlockMeta {
    pub last: u32,
    pub max_w: u8,
    // Where this block's varbyte gaps start in the docs bytes
    pub doc_off: u32,
}

// The whole index with the word info, the block info, the compressed doc ids and the weights
pub struct InvIndex {
    pub n_docs: u32,
    // The real weight is the one byte weight multiplied by this scale
    pub scale: f32,
    pub terms: Vec<TermMeta>,
    pub blocks: Vec<BlockMeta>,
    pub docs: Vec<u8>,
    pub weights: Vec<u8>,
}

// Turn a weight into a whole number from 1 up to 255
// It is never 0, so no posting ever disappears
pub fn quantize(w: f32, max: f32) -> u8 {
    (w / max * 255.0).round().clamp(1.0, 255.0) as u8
}

// Varbyte coding the same way as in pset2
// Each byte holds 7 bits of the number and the top bit says whether more bytes follow
pub fn vb_encode(mut n: u32, out: &mut Vec<u8>) {
    while n >= 128 {
        out.push((n & 127) as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

// Read one varbyte number and move the position past it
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
    // Build the index from the document vectors
    pub fn build(docs: &Csr) -> Self {
        let max = docs.entries.iter().map(|e| e.weight).fold(0.0f32, f32::max);
        let ncol = docs.ncol;

        // First count the postings for each word and then lay the lists out one word after another
        let mut start = vec![0usize; ncol + 1];
        for e in &docs.entries {
            start[e.term as usize + 1] += 1;
        }
        for t in 0..ncol {
            start[t + 1] += start[t];
        }
        let nnz = start[ncol];

        // Then fill in each doc id and weight
        // We go through the rows in order so every list comes out already sorted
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

        // Last we compress the doc ids into blocks of 128 gaps, and the gaps carry on from one block to the next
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

    // How many postings the index holds in total
    pub fn n_postings(&self) -> usize {
        self.weights.len()
    }

    // How many bytes the index takes in memory, which is about the same as on disk
    pub fn size_bytes(&self) -> usize {
        self.docs.len() + self.weights.len() + self.blocks.len() * 9 + self.terms.len() * 13
    }

    // Open a cursor at the start of one word's list
    pub fn cursor(&self, term: u32) -> Cursor<'_> {
        Cursor::new(self, term)
    }

    // Open a cursor for every query word that has postings
    // Each one comes with the query weight and the highest score that word could add
    // Scores inside the search loops are not scaled yet and finish scales them at the end
    fn open(&self, q: &[Entry]) -> Vec<(Cursor<'_>, f32, f32)> {
        q.iter()
            .filter(|e| (e.term as usize) < self.terms.len() && self.terms[e.term as usize].df > 0)
            .map(|e| {
                let c = self.cursor(e.term);
                // Add a tiny margin so float rounding can never make the bound too low
                let ub = e.weight * c.max_w() as f32 * (1.0 + 1e-6);
                (c, e.weight, ub)
            })
            .collect()
    }

    // Add up the postings read, scale the scores and give back the results best first
    fn finish(&self, top: TopK, cs: &[(Cursor, f32, f32)], stats: &mut QueryStats) -> Vec<(u32, f32)> {
        stats.postings_read += cs.iter().map(|c| c.0.postings_read).sum::<u64>();
        top.into_sorted().into_iter().map(|(d, s)| (d, s * self.scale)).collect()
    }

    // Score every document that has any of the query words, one document at a time
    // This is slow but always right, so we use it to check MaxScore and BMW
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

    // MaxScore from Turtle and Flood
    // The lists are sorted by the highest score each could add
    // The lists with the lowest bounds, whose bounds add up to no more than the current threshold, are non essential
    // A document found only in those lists can never make the top k
    // So we only pick new documents from the essential lists
    // It always gives the same top k as scoring everything
    pub fn search_maxscore(&self, q: &[Entry], k: usize, stats: &mut QueryStats) -> Vec<(u32, f32)> {
        let mut cs = self.open(q);
        cs.sort_by(|a, b| a.2.total_cmp(&b.2));
        let n = cs.len();
        let mut prefix = vec![0.0f32; n + 1];
        for i in 0..n {
            prefix[i + 1] = prefix[i] + cs[i].2;
        }
        let mut top = TopK::new(k);
        // The lists before the pivot are the non essential ones
        let mut pivot = 0;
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
            // Check the non essential lists from the highest bound down and stop once d cannot make it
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

    // Block Max WAND from Ding and Suel
    // WAND picks a pivot document using the bounds of whole lists
    // Then the bounds of the blocks at that document either show it is worth scoring
    // or let every list jump past its current block
    // It always gives the same top k as scoring everything
    pub fn search_bmw(&self, q: &[Entry], k: usize, stats: &mut QueryStats) -> Vec<(u32, f32)> {
        let mut cs = self.open(q);
        let n = cs.len();
        let mut top = TopK::new(k);
        loop {
            // The lists are nearly sorted every round so this is cheap
            cs.sort_by_key(|c| c.0.doc());
            let theta = top.threshold();

            // The pivot is the first list where the bounds of all the lists up to it add up to more than the threshold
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

            // Add up the block bounds at the pivot document and find the first document past any of these blocks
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
                    // No document before the pivot can beat the threshold, so move every list that is behind it up to the pivot
                    for c in cs[..p].iter_mut() {
                        if c.0.doc() < pd {
                            c.0.next_geq(pd);
                        }
                    }
                }
            } else {
                // Nothing from the pivot up to next_d can beat the threshold and nothing before the pivot can either
                // So every list up to the pivot jumps ahead to next_d
                for c in cs[..=p].iter_mut() {
                    if c.0.doc() < next_d {
                        c.0.next_geq(next_d);
                    }
                }
            }
        }
        self.finish(top, &cs, stats)
    }

    // Saving and loading

    // Save the index to a file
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

    // Load an index from a file and check that it is really one of ours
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

// Read exactly N bytes from the file
fn take<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

// A position in one word's posting list
// It only decodes a block when it really needs to and only one block at a time
pub struct Cursor<'a> {
    idx: &'a InvIndex,
    term: TermMeta,
    n_blocks: usize,
    block: usize,
    // A second block position that BMW uses to check block bounds, and it moves ahead without decoding
    sblock: usize,
    docids: [u32; BLOCK],
    len: usize,
    decoded: bool,
    pos: usize,
    cur: u32,
    pub postings_read: u64,
}

impl<'a> Cursor<'a> {
    // Make a cursor and move it to the first posting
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

    // The current doc id, or END once the list is used up
    #[inline]
    pub fn doc(&self) -> u32 {
        self.cur
    }

    // The one byte weight of the current posting, which needs to be multiplied by the scale to get the real value
    #[inline]
    pub fn weight(&self) -> u8 {
        self.idx.weights[self.term.post_off as usize + self.block * BLOCK + self.pos]
    }

    // The largest weight in this word's list
    pub fn max_w(&self) -> u8 {
        self.term.max_w
    }

    // How many documents this word is in
    pub fn df(&self) -> u32 {
        self.term.df
    }

    // The info for block b of this list
    #[inline]
    fn meta(&self, b: usize) -> &BlockMeta {
        &self.idx.blocks[self.term.first_block as usize + b]
    }

    // Give the largest weight and the last doc id of the block that holds the first document at or past d
    // It does this without decoding the block
    // If the list has no document at or past d it gives back zero and END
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

    // Move to the next posting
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

    // Move to the first posting with a doc id of at least k, and never move backwards
    pub fn next_geq(&mut self, k: u32) -> u32 {
        // Skip whole blocks using only their last doc id so we do not have to decode them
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

    // Decode the doc ids of the current block from the varbyte gaps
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

    // A small made up index with 600 documents and 5 words, so some lists cover several blocks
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

    // Score every document the slow way to get the right answer for the tests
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

    // Numbers should come back the same after varbyte coding and decoding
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

    // A cursor should visit every posting of its word in order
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
            // next_geq should land on the first document at or past k
            let mut c = idx.cursor(t);
            for k in [0, 5, 130, 131, 300, 599] {
                let exp = want.iter().copied().find(|&d| d >= k).unwrap_or(END);
                assert_eq!(c.next_geq(k), exp);
            }
        }
    }

    // Scoring every document through the index should match the slow way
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

    // A bigger random index with many blocks per list and uneven block bounds to test MaxScore and BMW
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

    // MaxScore and BMW should give the same top k as scoring everything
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

    // Saving an index and loading it back should give the same index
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
