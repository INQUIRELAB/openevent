pub(crate) enum F {
    None,
    U8(u8),
    I16(i16),
    I32(i32),
    I64(i64),
    Struct(Vec<u8>, usize),
    Off(N),
}

pub(crate) enum N {
    Table(Vec<F>),
    Str(Vec<u8>),
    Structs(Vec<u8>, usize, usize),
    Offs(Vec<N>),
}

impl F {
    fn size_align(&self) -> (usize, usize) {
        match self {
            F::None => (0, 1),
            F::U8(_) => (1, 1),
            F::I16(_) => (2, 2),
            F::I32(_) | F::Off(_) => (4, 4),
            F::I64(_) => (8, 8),
            F::Struct(b, a) => (b.len(), *a),
        }
    }
}

fn pad_to(buf: &mut Vec<u8>, base: usize, align: usize) {
    while (buf.len() - base) % align != 0 { buf.push(0); }
}

fn patch(buf: &mut [u8], at: usize, target: usize) {
    buf[at..at + 4].copy_from_slice(&((target - at) as u32).to_le_bytes());
}

fn put(buf: &mut Vec<u8>, base: usize, node: N) -> usize {
    match node {
        N::Str(s) => {
            pad_to(buf, base, 4);
            let at = buf.len();
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(&s);
            buf.push(0);
            at
        }
        N::Structs(bytes, size, align) => {
            let a = align.max(4);
            while (buf.len() + 4 - base) % a != 0 { buf.push(0); }
            let at = buf.len();
            buf.extend_from_slice(&((bytes.len() / size.max(1)) as u32).to_le_bytes());
            buf.extend_from_slice(&bytes);
            at
        }
        N::Offs(items) => {
            pad_to(buf, base, 4);
            let at = buf.len();
            buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
            let slots: Vec<usize> = (0..items.len()).map(|i| at + 4 + 4 * i).collect();
            buf.resize(buf.len() + 4 * items.len(), 0);
            for (slot, item) in slots.into_iter().zip(items) {
                let p = put(buf, base, item);
                patch(buf, slot, p);
            }
            at
        }
        N::Table(fields) => {
            let align = fields.iter().map(|f| f.size_align().1).max().unwrap_or(4).max(4);
            pad_to(buf, base, 2);
            let vt = buf.len();
            let vt_size = 4 + 2 * fields.len();
            let mut start = vt + vt_size;
            while (start - base) % align != 0 { start += 2; }
            let mut offsets = Vec::with_capacity(fields.len());
            let mut end = start + 4;
            for f in &fields {
                let (size, a) = f.size_align();
                if size == 0 { offsets.push(0); continue; }
                while (end - base) % a != 0 { end += 1; }
                offsets.push(end - start);
                end += size;
            }
            let table_size = end - start;
            buf.extend_from_slice(&(vt_size as u16).to_le_bytes());
            buf.extend_from_slice(&(table_size as u16).to_le_bytes());
            for o in &offsets { buf.extend_from_slice(&(*o as u16).to_le_bytes()); }
            buf.resize(start, 0);
            buf.extend_from_slice(&((start - vt) as i32).to_le_bytes());
            buf.resize(end, 0);
            let mut children = Vec::new();
            for (f, o) in fields.into_iter().zip(offsets) {
                let at = start + o;
                match f {
                    F::None => {}
                    F::U8(v) => buf[at] = v,
                    F::I16(v) => buf[at..at + 2].copy_from_slice(&v.to_le_bytes()),
                    F::I32(v) => buf[at..at + 4].copy_from_slice(&v.to_le_bytes()),
                    F::I64(v) => buf[at..at + 8].copy_from_slice(&v.to_le_bytes()),
                    F::Struct(b, _) => buf[at..at + b.len()].copy_from_slice(&b),
                    F::Off(n) => children.push((at, n)),
                }
            }
            for (at, n) in children {
                let p = put(buf, base, n);
                patch(buf, at, p);
            }
            start
        }
    }
}

pub(crate) fn finish(root: N, ident: Option<&[u8; 4]>, size_prefixed: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    if size_prefixed { buf.extend_from_slice(&[0; 4]); }
    let slot = buf.len();
    buf.extend_from_slice(&[0; 4]);
    if let Some(id) = ident { buf.extend_from_slice(id); }
    let at = put(&mut buf, 0, root);
    patch(&mut buf, slot, at);
    pad_to(&mut buf, 0, 8);
    if size_prefixed {
        let n = (buf.len() - 4) as u32;
        buf[..4].copy_from_slice(&n.to_le_bytes());
    }
    buf
}

#[derive(Clone, Copy)]
pub(crate) struct T<'a> {
    pub b: &'a [u8],
    pub pos: usize,
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| "flatbuffer offset out of range".into())
}

impl<'a> T<'a> {
    pub fn root(b: &'a [u8]) -> Result<Self, String> {
        let pos = u32_at(b, 0)? as usize;
        T::at(b, pos)
    }
    pub fn at(b: &'a [u8], pos: usize) -> Result<Self, String> {
        if pos + 4 > b.len() { return Err("flatbuffer table out of range".into()); }
        Ok(T { b, pos })
    }
    fn slot(&self, i: usize) -> Result<Option<usize>, String> {
        let so = i32::from_le_bytes(self.b[self.pos..self.pos + 4].try_into().unwrap()) as i64;
        let vt = usize::try_from(self.pos as i64 - so).map_err(|_| "flatbuffer vtable out of range")?;
        let vsize = self.b.get(vt..vt + 2).map(|s| u16::from_le_bytes(s.try_into().unwrap())).ok_or("flatbuffer vtable out of range")? as usize;
        if 4 + 2 * i + 2 > vsize { return Ok(None); }
        let o = self.b.get(vt + 4 + 2 * i..vt + 6 + 2 * i).map(|s| u16::from_le_bytes(s.try_into().unwrap())).ok_or("flatbuffer vtable out of range")? as usize;
        Ok((o != 0).then_some(self.pos + o))
    }
    pub fn scalar<const W: usize>(&self, i: usize) -> Result<Option<[u8; W]>, String> {
        match self.slot(i)? {
            None => Ok(None),
            Some(at) => self.b.get(at..at + W).map(|s| Some(s.try_into().unwrap())).ok_or_else(|| "flatbuffer field out of range".into()),
        }
    }
    pub fn i64(&self, i: usize, d: i64) -> Result<i64, String> { Ok(self.scalar::<8>(i)?.map_or(d, i64::from_le_bytes)) }
    pub fn i32(&self, i: usize, d: i32) -> Result<i32, String> { Ok(self.scalar::<4>(i)?.map_or(d, i32::from_le_bytes)) }
    pub fn i16(&self, i: usize, d: i16) -> Result<i16, String> { Ok(self.scalar::<2>(i)?.map_or(d, i16::from_le_bytes)) }
    pub fn u8(&self, i: usize, d: u8) -> Result<u8, String> { Ok(self.scalar::<1>(i)?.map_or(d, |b| b[0])) }
    fn target(&self, i: usize) -> Result<Option<usize>, String> {
        match self.slot(i)? {
            None => Ok(None),
            Some(at) => Ok(Some(at + u32_at(self.b, at)? as usize)),
        }
    }
    pub fn table(&self, i: usize) -> Result<Option<T<'a>>, String> {
        self.target(i)?.map(|p| T::at(self.b, p)).transpose()
    }
    pub fn vector(&self, i: usize) -> Result<Option<(usize, usize)>, String> {
        match self.target(i)? {
            None => Ok(None),
            Some(p) => Ok(Some((p + 4, u32_at(self.b, p)? as usize))),
        }
    }
    pub fn string(&self, i: usize) -> Result<Option<&'a str>, String> {
        match self.vector(i)? {
            None => Ok(None),
            Some((p, n)) => self.b.get(p..p + n).map(|s| std::str::from_utf8(s).map_err(|_| "flatbuffer string is not UTF-8".to_string())).transpose()
                .and_then(|s| s.ok_or_else(|| "flatbuffer string out of range".into())).map(Some),
        }
    }
    pub fn tables(&self, i: usize) -> Result<Vec<T<'a>>, String> {
        let Some((p, n)) = self.vector(i)? else { return Ok(Vec::new()) };
        if p + 4 * n > self.b.len() { return Err("flatbuffer vector out of range".into()); }
        (0..n).map(|k| { let at = p + 4 * k; T::at(self.b, at + u32_at(self.b, at)? as usize) }).collect()
    }
}
