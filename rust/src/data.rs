//! Input views and validation shared by FM and FFM kernels.
//!
//! Pure Rust (no pyo3 types) so the math kernels stay unit-testable;
//! errors are `String`s mapped to Python exceptions in `lib.rs`.

use rayon::prelude::*;

use crate::train::{threads_for, CHUNKS_PER_THREAD};

/// Borrowed view over a CSR matrix (scipy `indptr`/`indices`/`data` triple).
pub struct CsrView<'a> {
    pub indptr: &'a [i64],
    pub indices: &'a [i64],
    pub data: &'a [f64],
}

impl<'a> CsrView<'a> {
    pub fn new(
        indptr: &'a [i64],
        indices: &'a [i64],
        data: &'a [f64],
        n_cols: usize,
    ) -> Result<Self, String> {
        if indptr.is_empty() {
            return Err("indptr must have length n_rows + 1 (>= 1)".into());
        }
        if indices.len() != data.len() {
            return Err(format!(
                "indices and data length mismatch: {} vs {}",
                indices.len(),
                data.len()
            ));
        }
        if *indptr.last().unwrap() as usize != data.len() || indptr[0] != 0 {
            return Err("indptr must start at 0 and end at nnz".into());
        }
        if indptr.windows(2).any(|p| p[1] < p[0]) {
            return Err("indptr must be non-decreasing".into());
        }
        if indices.iter().any(|&i| i < 0 || i as usize >= n_cols) {
            return Err(format!("column index out of range [0, {n_cols})"));
        }
        Ok(Self {
            indptr,
            indices,
            data,
        })
    }

    pub fn n_rows(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Mean number of stored entries per row, rounded up.
    pub fn mean_nnz(&self) -> usize {
        self.data.len().div_ceil(self.n_rows().max(1))
    }

    /// The most stored entries in one row.
    pub fn max_nnz(&self) -> usize {
        self.indptr.windows(2).map(|p| (p[1] - p[0]) as usize).max().unwrap_or(0)
    }

    /// Nonzero (column indices, values) of row `r`.
    pub fn row(&self, r: usize) -> (&[i64], &[f64]) {
        let lo = self.indptr[r] as usize;
        let hi = self.indptr[r + 1] as usize;
        (&self.indices[lo..hi], &self.data[lo..hi])
    }
}

impl CsrView<'_> {
    /// Whether no row lists a column twice. Each coordinate then gets one gradient
    /// per row, which lets the per-row kernels update the parameters in place.
    pub fn rows_are_unique(&self, n_cols: usize) -> bool {
        let mut last_row: Vec<usize> = Vec::new(); // allocated at the first unsorted row
        for r in 0..self.n_rows() {
            let (indices, _) = self.row(r);
            if indices.windows(2).all(|p| p[0] < p[1]) {
                continue;
            }
            if last_row.is_empty() {
                last_row = vec![usize::MAX; n_cols];
            }
            for &i in indices {
                if last_row[i as usize] == r {
                    return false;
                }
                last_row[i as usize] = r;
            }
        }
        true
    }
}

/// The rows to predict: CSR, or dense row-major with exact zeros skipped.
pub enum Rows<'a> {
    Csr(&'a CsrView<'a>),
    Dense { x: &'a [f64], n_features: usize },
}

impl Rows<'_> {
    /// Read row `r` into `idx` and return its values, which `val` may back.
    #[inline(always)]
    pub fn read<'b>(&'b self, r: usize, idx: &mut Vec<usize>, val: &'b mut Vec<f64>) -> &'b [f64] {
        match self {
            Rows::Csr(csr) => {
                let (indices, values) = csr.row(r);
                idx.clear();
                idx.extend(indices.iter().map(|&i| i as usize));
                values
            }
            Rows::Dense { x, n_features } => {
                dense_row_nonzeros(&x[r * n_features..(r + 1) * n_features], idx, val);
                val
            }
        }
    }

    /// Predict `n_rows` rows with `score(first row, output)`, split over threads.
    /// `row_cost(z)` is the work for a row of `z` nonzeros. Rows are independent, so
    /// the result does not depend on `n_jobs`.
    pub fn predict(
        &self,
        n_rows: usize,
        n_jobs: usize,
        row_cost: impl Fn(usize) -> usize,
        score: impl Fn(usize, &mut [f64]) + Sync,
    ) -> Vec<f64> {
        let mut out = vec![0.0; n_rows];
        if n_rows == 0 {
            return out;
        }
        let z = match self {
            Rows::Csr(csr) => csr.mean_nnz(),
            Rows::Dense { n_features, .. } => *n_features,
        };
        let threads = threads_for(n_jobs, n_rows * row_cost(z), 1 << 17);
        if threads == 1 {
            score(0, &mut out);
        } else {
            let len = n_rows.div_ceil(CHUNKS_PER_THREAD * threads);
            out.par_chunks_mut(len).enumerate().for_each(|(c, part)| score(c * len, part));
        }
        out
    }
}

/// Collect nonzero (index, value) pairs of one dense row, matching the
/// Python reference (`np.nonzero`: exact-zero entries are skipped).
pub fn dense_row_nonzeros(row: &[f64], idx_buf: &mut Vec<usize>, val_buf: &mut Vec<f64>) {
    idx_buf.clear();
    val_buf.clear();
    for (i, &x) in row.iter().enumerate() {
        if x != 0.0 {
            idx_buf.push(i);
            val_buf.push(x);
        }
    }
}

pub fn check_field_ids(field_ids: &[i64], n_features: usize, n_fields: usize) -> Result<(), String> {
    if field_ids.len() != n_features {
        return Err(format!(
            "field_ids length {} does not match n_features {}",
            field_ids.len(),
            n_features
        ));
    }
    if field_ids.iter().any(|&f| f < 0 || f as usize >= n_fields) {
        return Err(format!("field id out of range [0, {n_fields})"));
    }
    Ok(())
}
