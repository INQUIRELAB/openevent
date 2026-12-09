//! Input windows borrowed by whole-read jobs. All owners are traversal-local, outside the worker factory.
use std::ops::{Deref, Range};
use std::sync::Arc;

pub(super) enum Input {
    Owned(Vec<u8>),
    Window { bytes: Arc<Vec<u8>>, range: Range<usize> },
}

impl Default for Input {
    fn default() -> Self { Self::Owned(Vec::new()) }
}

impl From<Vec<u8>> for Input {
    fn from(bytes: Vec<u8>) -> Self { Self::Owned(bytes) }
}

impl Deref for Input {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Window { bytes, range } => &bytes[range.clone()],
        }
    }
}

impl Input {
    /// Lend bytes without changing the reader's logical cache. Serial input remains an owned vector.
    pub(super) fn lend(&mut self, range: Range<usize>) -> Self {
        assert!(range.start <= range.end && range.end <= self.len());
        if let Self::Owned(bytes) = self {
            let bytes = Arc::new(std::mem::take(bytes));
            let len = bytes.len();
            *self = Self::Window { bytes, range: 0..len };
        }
        let Self::Window { bytes, range: cached } = self else { unreachable!() };
        Self::Window { bytes: bytes.clone(), range: cached.start + range.start..cached.start + range.end }
    }

    /// A returned job may release an old window while another one still holds the current cache.
    /// Keep one recovered vector across cache hits, until a later miss needs it.
    pub(super) fn recycle(self, spare: &mut Option<Vec<u8>>) {
        let bytes = match self {
            Self::Owned(bytes) => Some(bytes),
            Self::Window { bytes, .. } => Arc::try_unwrap(bytes).ok(),
        };
        if let Some(bytes) = bytes {
            if bytes.capacity() > spare.as_ref().map_or(0, Vec::capacity) { *spare = Some(bytes); }
        }
    }

    /// A miss can mutate only an exclusively owned vector. Other jobs keep immutable old windows.
    pub(super) fn take_buffer(&mut self, spare: &mut Option<Vec<u8>>) -> Vec<u8> {
        let own = match std::mem::take(self) {
            Self::Owned(bytes) => Some(bytes),
            Self::Window { bytes, .. } => Arc::try_unwrap(bytes).ok(),
        };
        match own {
            Some(bytes) if bytes.capacity() >= spare.as_ref().map_or(0, Vec::capacity) => bytes,
            Some(bytes) => {
                let replacement = spare.take().unwrap();
                if bytes.capacity() > 0 { *spare = Some(bytes); }
                replacement
            }
            None => spare.take().unwrap_or_default(),
        }
    }

    pub(super) fn cleared(spare: &mut Option<Vec<u8>>) -> Self {
        let mut bytes = spare.take().unwrap_or_default();
        bytes.clear();
        Self::Owned(bytes)
    }

    /// Jobs and held packets have left the traversal. Retain only the reader's ordinary last cache.
    pub(super) fn reclaim(&mut self) {
        *self = match std::mem::take(self) {
            Self::Owned(bytes) => Self::Owned(bytes),
            Self::Window { bytes, range } => match Arc::try_unwrap(bytes) {
                Ok(bytes) => {
                    debug_assert_eq!(range, 0..bytes.len());
                    Self::Owned(bytes)
                }
                Err(bytes) => Self::Window { bytes, range },
            },
        };
    }
}
