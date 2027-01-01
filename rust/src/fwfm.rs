//! FwFM kernels (docs/math_spec_fwfm.md).
//!
//! y_hat = w0 + sum_i w_i x_i + sum_{i<j} r_{f_i f_j} <v_i, v_j> x_i x_j
//!
//! `v` is FM-shaped row-major (n_features, k); `r` is row-major
//! (n_fields, n_fields) with only the upper triangle (incl. diagonal) read via
//! (min(f_i,f_j), max(f_i,f_j)). O(z^2 k) per row via the explicit pair loop
//! (a ascending, b ascending) — the same operation order as the NumPy
//! reference; no FM-style factorization.

use std::ops::Range;

use crate::data::{CsrView, Rows};
use crate::optimizer::{
    block_len, kernel, step_blocks, AdamStateMut, FtrlStateMut, GroupStateMut, Hyper, Loss,
    McGroupState, McState, Optimizer,
};
use crate::train::{dot, fit_batches, split_off, Family, ParamsMut, RowLoss, Target};

#[inline(always)]
fn pair_slot(fa: usize, fb: usize, n_fields: usize) -> usize {
    let (pa, pb) = if fa <= fb { (fa, fb) } else { (fb, fa) };
    pa * n_fields + pb
}

/// Score one row given its nonzero (index, value) pairs, passing each pair's
/// `<v_i, v_j>` to `keep` in loop order.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fwfm_score_row(
    indices: &[usize],
    values: &[f64],
    field_ids: &[i64],
    w0: f64,
    w: &[f64],
    v: &[f64],
    r: &[f64],
    n_fields: usize,
    k: usize,
    mut keep: impl FnMut(f64),
) -> f64 {
    let mut s = w0;
    for (&i, &x) in indices.iter().zip(values) {
        s += w[i] * x;
    }
    for a in 0..indices.len() {
        let (i, xi) = (indices[a], values[a]);
        let fi = field_ids[i] as usize;
        let vi = &v[i * k..][..k];
        for b in (a + 1)..indices.len() {
            let (j, xj) = (indices[b], values[b]);
            let fj = field_ids[j] as usize;
            let vj = &v[j * k..][..k];
            let product = dot(vi, vj);
            keep(product);
            s += r[pair_slot(fi, fj, n_fields)] * product * xi * xj;
        }
    }
    s
}

kernel! {
    fn score_rows<K>[k](
        rows: &Rows<'_>, start: usize, out: &mut [f64], field_ids: &[i64], w0: f64, w: &[f64],
        v: &[f64], r: &[f64], n_fields: usize, k: usize,
    ) {
        let k = block_len::<K>(k);
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        for (p, out) in out.iter_mut().enumerate() {
            let values = rows.read(start + p, &mut idx, &mut val);
            *out = fwfm_score_row(&idx, values, field_ids, w0, w, v, r, n_fields, k, |_| {});
        }
    }
}

/// FwFM prediction for `n_rows` rows. The result does not depend on `n_jobs`.
#[allow(clippy::too_many_arguments)]
pub fn predict(
    rows: &Rows<'_>,
    n_rows: usize,
    field_ids: &[i64],
    w0: f64,
    w: &[f64],
    v: &[f64],
    r: &[f64],
    n_fields: usize,
    k: usize,
    n_jobs: usize,
) -> Vec<f64> {
    rows.predict(n_rows, n_jobs, |z| z * z * k, |start, out| {
        score_rows(rows, start, out, field_ids, w0, w, v, r, n_fields, k)
    })
}

/// Per-FwFM mini-batch gradient scratch (docs/math_spec_fwfm.md): `gw`/`gv`
/// over touched features (FM-shaped) plus `gr` over touched upper-triangle
/// field pairs. Backing arrays stay zero between batches (`flush` clears
/// exactly the touched entries).
///
/// `pub(crate)` (fields included) so the CUDA training path can load a
/// device-accumulated batch into the same buffers and reuse `flush` — the
/// optimizer semantics live in exactly one place (like `FmGradAccum` /
/// `FfmGradAccum`).
pub(crate) struct FwfmGradAccum {
    pub(crate) g_w0: f64,
    pub(crate) gw: Vec<f64>,             // n_features
    pub(crate) gv: Vec<f64>,             // n_features * k
    pub(crate) gr: Vec<f64>,             // n_fields * n_fields (upper triangle used)
    pub(crate) touched: Vec<usize>,      // features touched this batch
    pub(crate) seen: Vec<bool>,          // n_features
    pub(crate) touched_pair: Vec<usize>, // pair slots (pa * n_fields + pb, pa <= pb)
    pub(crate) seen_pair: Vec<bool>,     // n_fields * n_fields
    features: Range<usize>,              // the n_features features it covers
    first: bool,                         // whether the bias and `r` belong to it
}

impl FwfmGradAccum {
    #[cfg(all(feature = "cuda-backend", not(target_os = "macos")))]
    pub(crate) fn new(n_features: usize, n_fields: usize, k: usize) -> Self {
        Self::for_range(0..n_features, true, n_fields, k)
    }

    /// For one range of features; `first` adds the bias and the pair weights.
    fn for_range(features: Range<usize>, first: bool, n_fields: usize, k: usize) -> Self {
        let n_features = features.len();
        Self {
            g_w0: 0.0,
            gw: vec![0.0; n_features],
            gv: vec![0.0; n_features * k],
            gr: vec![0.0; n_fields * n_fields],
            touched: Vec::new(),
            seen: vec![false; n_features],
            touched_pair: Vec::new(),
            seen_pair: vec![false; n_fields * n_fields],
            features,
            first,
        }
    }

    /// Add one row's data-gradient (`g` = dL/ds, already weighted) for the covered
    /// features, reading the frozen factors `v` of all features, the pair weights `r`
    /// and the pair products `dots` from `fwfm_score_row`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn add_row(
        &mut self,
        idx: &[usize],
        values: &[f64],
        field_ids: &[i64],
        g: f64,
        v: &[f64],
        r: &[f64],
        dots: &[f64],
        n_fields: usize,
        k: usize,
    ) {
        if self.first {
            self.g_w0 += g;
            let mut dots = dots.iter();
            for (a, (&i, &xi)) in idx.iter().zip(values).enumerate() {
                for (&j, &xj) in idx[a + 1..].iter().zip(&values[a + 1..]) {
                    let slot = pair_slot(field_ids[i] as usize, field_ids[j] as usize, n_fields);
                    self.add_pair(slot, g * xi * xj * dots.next().unwrap());
                }
            }
        }
        for (a, (&i, &xi)) in idx.iter().zip(values).enumerate() {
            if !self.features.contains(&i) {
                continue;
            }
            let (at, fi) = (i - self.features.start, field_ids[i] as usize);
            if !self.seen[at] {
                self.seen[at] = true;
                self.touched.push(at);
            }
            self.gw[at] += g * xi;
            let gv = &mut self.gv[at * k..][..k];
            for (b, (&j, &xj)) in idx.iter().zip(values).enumerate() {
                if a == b {
                    continue;
                }
                // The same rounding for both ends of a pair.
                let coef = if a < b { g * xi * xj } else { g * xj * xi };
                let cr = coef * r[pair_slot(fi, field_ids[j] as usize, n_fields)];
                for (g, x) in gv.iter_mut().zip(&v[j * k..][..k]) {
                    *g += cr * x;
                }
            }
        }
    }

    /// Add to the gradient of one field-pair weight.
    #[inline(always)]
    fn add_pair(&mut self, slot: usize, g: f64) {
        self.gr[slot] += g;
        if !self.seen_pair[slot] {
            self.seen_pair[slot] = true;
            self.touched_pair.push(slot);
        }
    }

    /// Step the pair weights that have a gradient, clearing it.
    #[inline(always)]
    fn apply_pairs(&mut self, r: &mut [f64], rst: &mut GroupStateMut<'_>, bsz: f64, h: &Hyper) {
        step_blocks(
            &self.touched_pair, r, &mut self.gr, bsz, h.l1_factors, h.l2_factors, rst, 1, h.lr,
            h.opt,
        );
        for &slot in &self.touched_pair {
            self.seen_pair[slot] = false;
        }
        self.touched_pair.clear();
    }

    /// Apply one update per touched coordinate (w0, then w, then V, then R per
    /// touched pair), clearing the touched entries.
    fn apply(&mut self, p: &mut ParamsMut<'_>, bsz: f64, k: usize, h: &Hyper) {
        if self.first {
            p.step_w0(self.g_w0, bsz, h);
            self.g_w0 = 0.0;
            self.apply_pairs(p.r, &mut p.r_st, bsz, h);
        }
        step_blocks(
            &self.touched, p.w, &mut self.gw, bsz, h.l1_linear, h.l2_linear, &mut p.w_st, 1, h.lr,
            h.opt,
        );
        step_blocks(
            &self.touched, p.v, &mut self.gv, bsz, h.l1_factors, h.l2_factors, &mut p.v_st, k,
            h.lr, h.opt,
        );
        for &i in &self.touched {
            self.seen[i] = false;
        }
        self.touched.clear();
    }

    /// `apply` for callers that keep the parameters and their state apart.
    #[cfg(all(feature = "cuda-backend", not(target_os = "macos")))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flush(
        &mut self,
        bsz: f64,
        w0: &mut f64,
        w: &mut [f64],
        v: &mut [f64],
        r: &mut [f64],
        acc_w0: &mut f64,
        acc_w: &mut [f64],
        acc_v: &mut [f64],
        adam: &mut AdamStateMut<'_>,
        ftrl: &mut FtrlStateMut<'_>,
        rst: &mut GroupStateMut<'_>,
        k: usize,
        opt: Optimizer,
        lr: f64,
        l1_linear: f64,
        l2_linear: f64,
        l1_factors: f64,
        l2_factors: f64,
    ) {
        let h = Hyper { opt, lr, l1_linear, l2_linear, l1_factors, l2_factors };
        let mut p = ParamsMut::new(w0, w, v, acc_w0, acc_w, acc_v, adam, ftrl);
        (p.r, p.r_st) = (r, rst.reborrow());
        self.apply(&mut p, bsz, k, &h);
    }
}

kernel! {
    /// Per-row training (batch_size = 1) of one model per class, for rows that list
    /// no column twice: the same result as a one-row batch. The factor gradients are
    /// local to the row, (nonzeros, k); `pairs` only collects the pair weights'.
    fn fit_rows<K>[k](
        csr: &CsrView<'_>, row_orders: &[i64], loss: &RowLoss<'_>, field_ids: &[i64],
        models: &mut [ParamsMut<'_>], pairs: &mut FwfmGradAccum, n_fields: usize, k: usize,
        h: &Hyper,
    ) {
        let k = block_len::<K>(k);
        let mut s = vec![0.0; models.len()];
        let (mut idx, mut fields): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let (mut grad, mut dots): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        for &row in row_orders {
            let (indices, values) = csr.row(row as usize);
            let z = indices.len();
            idx.clear();
            idx.extend(indices.iter().map(|&i| i as usize));
            fields.clear();
            fields.extend(idx.iter().map(|&i| field_ids[i] as usize));
            dots.clear();
            for (s, p) in s.iter_mut().zip(models.iter()) {
                *s = fwfm_score_row(
                    &idx, values, field_ids, p.w0[0], p.w, p.v, p.r, n_fields, k,
                    |dot| dots.push(dot),
                );
            }
            loss.grad(row as usize, &mut s);
            let mut dots = dots.iter();
            for (&g, p) in s.iter().zip(models.iter_mut()) {
                grad.clear();
                grad.resize(z * k, 0.0);
                for a in 0..z {
                    let (head, tail) = grad.split_at_mut((a + 1) * k);
                    let ga = &mut head[a * k..][..k];
                    let va = &p.v[idx[a] * k..][..k];
                    for b in (a + 1)..z {
                        let slot = pair_slot(fields[a], fields[b], n_fields);
                        let coef = g * values[a] * values[b];
                        let cr = coef * p.r[slot];
                        let gb = &mut tail[(b - a - 1) * k..][..k];
                        let vb = &p.v[idx[b] * k..][..k];
                        for t in 0..k {
                            ga[t] += cr * vb[t];
                            gb[t] += cr * va[t];
                        }
                        pairs.add_pair(slot, coef * dots.next().unwrap());
                    }
                }
                p.step_w0(g, 1.0, h);
                for a in 0..z {
                    p.step_w(idx[a], g * values[a], h);
                    p.step_v(idx[a] * k, &grad[a * k..][..k], h);
                }
                pairs.apply_pairs(p.r, &mut p.r_st, 1.0, h);
            }
        }
    }
}

/// Train an FwFM in place (docs/math_spec_fwfm.md). Mirrors
/// `_reference_train.fwfm_fit_reference`: per-batch data-gradients from the
/// frozen batch-start parameters, batch-mean update once per touched
/// coordinate (lazy L2; update order w0 -> w/V -> R; R is regularized with
/// l1/l2_factors). Up to `n_jobs` (>= 1) threads share a batch (see
/// `fit_batches`), which does not change the result.
/// `adam`/`ftrl` carry the w0/w/V state, `rst` the R group — kernel-local or
/// caller-provided for the epoch-driven early-stopping hand-off.
#[allow(clippy::too_many_arguments)]
pub fn fit_csr(
    csr: &CsrView,
    y: &[f64],
    sample_weight: &[f64],
    field_ids: &[i64],
    w0: &mut f64,
    w: &mut [f64],
    v: &mut [f64],
    r: &mut [f64],
    acc_w0: &mut f64,
    acc_w: &mut [f64],
    acc_v: &mut [f64],
    mut adam: AdamStateMut<'_>,
    mut ftrl: FtrlStateMut<'_>,
    rst: GroupStateMut<'_>,
    n_fields: usize,
    k: usize,
    loss: Loss,
    opt: Optimizer,
    lr: f64,
    l1_linear: f64,
    l2_linear: f64,
    l1_factors: f64,
    l2_factors: f64,
    n_rows: usize,
    batch_size: usize,
    n_jobs: usize,
    row_orders: &[i64],
) {
    let n = w.len();
    let h = Hyper { opt, lr, l1_linear, l2_linear, l1_factors, l2_factors };
    let loss = RowLoss { sample_weight, target: Target::Scalar { y, loss } };
    let mut p = ParamsMut::new(w0, w, v, acc_w0, acc_w, acc_v, &mut adam, &mut ftrl);
    (p.r, p.r_st) = (r, rst);
    let models = std::slice::from_mut(&mut p);
    if batch_size == 1 && csr.rows_are_unique(n) {
        let mut pairs = FwfmGradAccum::for_range(0..0, true, n_fields, k);
        return fit_rows(csr, row_orders, &loss, field_ids, models, &mut pairs, n_fields, k, &h);
    }
    let fwfm = FwFm { field_ids, n_fields, k, z_max: csr.max_nnz() };
    let row_cost = csr.mean_nnz().pow(2) * k;
    fit_batches(&fwfm, csr, &loss, models, &h, row_cost, n_rows, batch_size, n_jobs, row_orders);
}

/// The FwFM in the mini-batch loop. `kept` holds the `<v_i, v_j>` of a row's pairs.
struct FwFm<'a> {
    field_ids: &'a [i64],
    n_fields: usize,
    k: usize,
    z_max: usize,
}

kernel! {
    fn score_block<K>[k](
        csr: &CsrView<'_>, rows: &[i64], loss: &RowLoss<'_>, field_ids: &[i64], n_fields: usize,
        models: &[ParamsMut<'_>], g: &mut [f64], dots: &mut [f64], dots_len: usize, k: usize,
    ) {
        let (k, n_classes) = (block_len::<K>(k), models.len());
        let mut idx: Vec<usize> = Vec::new();
        for (b, &row) in rows.iter().enumerate() {
            let (indices, values) = csr.row(row as usize);
            idx.clear();
            idx.extend(indices.iter().map(|&i| i as usize));
            let g = &mut g[b * n_classes..][..n_classes];
            for (c, p) in models.iter().enumerate() {
                let mut dots = dots[(b * n_classes + c) * dots_len..][..dots_len].iter_mut();
                g[c] = fwfm_score_row(
                    &idx, values, field_ids, p.w0[0], p.w, p.v, p.r, n_fields, k,
                    |dot| *dots.next().unwrap() = dot,
                );
            }
            loss.grad(row as usize, g);
        }
    }
}

kernel! {
    fn add_block<K>[k](
        csr: &CsrView<'_>, rows: &[i64], c: usize, n_classes: usize, field_ids: &[i64],
        n_fields: usize, v: &[f64], r: &[f64], g: &[f64], dots: &[f64], dots_len: usize,
        acc: &mut FwfmGradAccum, k: usize,
    ) {
        let k = block_len::<K>(k);
        let mut idx: Vec<usize> = Vec::new();
        for (b, &row) in rows.iter().enumerate() {
            let (indices, values) = csr.row(row as usize);
            idx.clear();
            idx.extend(indices.iter().map(|&i| i as usize));
            let at = b * n_classes + c;
            let dots = &dots[at * dots_len..][..dots_len];
            acc.add_row(&idx, values, field_ids, g[at], v, r, dots, n_fields, k);
        }
    }
}

impl Family for FwFm<'_> {
    type Acc = FwfmGradAccum;

    fn acc(&self, features: Range<usize>, first: bool) -> FwfmGradAccum {
        FwfmGradAccum::for_range(features, first, self.n_fields, self.k)
    }

    fn kept(&self) -> usize {
        self.z_max * self.z_max.saturating_sub(1) / 2
    }

    fn score(
        &self, csr: &CsrView, rows: &[i64], loss: &RowLoss<'_>, models: &[ParamsMut<'_>],
        g: &mut [f64], kept: &mut [f64],
    ) {
        let n_kept = self.kept();
        score_block(
            csr, rows, loss, self.field_ids, self.n_fields, models, g, kept, n_kept, self.k,
        );
    }

    fn add(
        &self, csr: &CsrView, rows: &[i64], c: usize, n_classes: usize, model: &ParamsMut<'_>,
        g: &[f64], kept: &[f64], acc: &mut FwfmGradAccum,
    ) {
        let (v, r, n_kept) = (&*model.v, &*model.r, self.kept());
        add_block(
            csr, rows, c, n_classes, self.field_ids, self.n_fields, v, r, g, kept, n_kept, acc,
            self.k,
        );
    }

    fn apply(&self, acc: &mut FwfmGradAccum, p: &mut ParamsMut<'_>, bsz: f64, h: &Hyper) {
        acc.apply(p, bsz, self.k, h);
    }
}

/// Train a multiclass (softmax) FwFM in place: one FwFM per class coupled by
/// the softmax gradient, mirroring `fwfm_fit_multiclass_reference`. `w0` (C,),
/// `w` (C, n), `v` (C, n, k), `r` (C, F, F) row-major; `st`/`rst` hold the
/// per-class optimizer state. `n_jobs` as in `fm::fit_multiclass_csr`.
#[allow(clippy::too_many_arguments)]
pub fn fit_multiclass_csr(
    csr: &CsrView,
    y: &[i64],
    sample_weight: &[f64],
    field_ids: &[i64],
    w0: &mut [f64],
    w: &mut [f64],
    v: &mut [f64],
    r: &mut [f64],
    st: McState<'_>,
    rst: McGroupState<'_>,
    n_features: usize,
    n_fields: usize,
    k: usize,
    opt: Optimizer,
    lr: f64,
    l1_linear: f64,
    l2_linear: f64,
    l1_factors: f64,
    l2_factors: f64,
    label_smoothing: f64,
    n_rows: usize,
    batch_size: usize,
    n_jobs: usize,
    row_orders: &[i64],
) {
    let n = n_features;
    let h = Hyper { opt, lr, l1_linear, l2_linear, l1_factors, l2_factors };
    let loss = RowLoss { sample_weight, target: Target::Softmax { y, smoothing: label_smoothing } };
    let rc = n_fields * n_fields;
    let (mut r, mut r_st) = (r, GroupStateMut {
        acc: rst.acc, m: rst.m, s: rst.s, t: rst.t, z: rst.z, n: rst.n,
    });
    let mut models = st.split(w0, w, v, n, n * k);
    for p in &mut models {
        (p.r, p.r_st) = (split_off(&mut r, rc), r_st.split_off(rc));
    }
    if batch_size == 1 && csr.rows_are_unique(n) {
        let (models, mut pairs) = (&mut models, FwfmGradAccum::for_range(0..0, true, n_fields, k));
        return fit_rows(csr, row_orders, &loss, field_ids, models, &mut pairs, n_fields, k, &h);
    }
    let fwfm = FwFm { field_ids, n_fields, k, z_max: csr.max_nnz() };
    let row_cost = csr.mean_nnz().pow(2) * k;
    fit_batches(
        &fwfm, csr, &loss, &mut models, &h, row_cost, n_rows, batch_size, n_jobs, row_orders,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::{sigmoid, AdamBuf, FtrlBuf};

    #[allow(clippy::too_many_arguments)]
    fn predict_dense(x: &[f64], n_rows: usize, n_features: usize, field_ids: &[i64], w0: f64, w: &[f64], v: &[f64], r: &[f64], n_fields: usize, k: usize) -> Vec<f64> {
        predict(&Rows::Dense { x, n_features }, n_rows, field_ids, w0, w, v, r, n_fields, k, 1)
    }

    fn predict_csr(csr: &CsrView, field_ids: &[i64], w0: f64, w: &[f64], v: &[f64], r: &[f64], n_fields: usize, k: usize) -> Vec<f64> {
        predict(&Rows::Csr(csr), csr.n_rows(), field_ids, w0, w, v, r, n_fields, k, 1)
    }

    #[test]
    fn ones_r_matches_plain_fm() {
        // With R = ones, FwFM == FM: x = (2, 3), v_0 = (1, 0), v_1 = (1, 1),
        // w = (0.5, -1), w0 = 0.25 -> 4.25 (same case as fm::tests).
        let (w0, w, v, k) = (0.25, vec![0.5, -1.0], vec![1.0, 0.0, 1.0, 1.0], 2);
        let r = vec![1.0; 4]; // 2 fields
        let out = predict_dense(&[2.0, 3.0], 1, 2, &[0, 1], w0, &w, &v, &r, 2, k);
        assert!((out[0] - 4.25).abs() < 1e-12);
    }

    #[test]
    fn r_weights_scale_the_pairwise_term() {
        // Same as above but r_{01} = 2 doubles the pairwise part:
        // pairwise = <v0, v1> * 2 * 3 = 6 -> 0.25 + (1.0 - 3.0) + 2 * 6 = 10.25
        let (w0, w, v, k) = (0.25, vec![0.5, -1.0], vec![1.0, 0.0, 1.0, 1.0], 2);
        let mut r = vec![1.0; 4];
        r[1] = 2.0; // slot (0, 1)
        let out = predict_dense(&[2.0, 3.0], 1, 2, &[0, 1], w0, &w, &v, &r, 2, k);
        assert!((out[0] - 10.25).abs() < 1e-12);
    }

    #[test]
    fn training_decreases_logistic_loss() {
        let indptr = [0i64, 2, 4];
        let indices = [0i64, 1, 0, 1];
        let data = [1.0, 1.0, 1.0, -1.0];
        let csr = CsrView::new(&indptr, &indices, &data, 2).unwrap();
        let field_ids = [0i64, 1];
        let y = [1.0, 0.0];
        let (mut w0, mut w) = (0.0, vec![0.0; 2]);
        let mut v = vec![0.01; 2 * 2];
        let mut r = vec![1.0; 4];
        let loss = |w0: f64, w: &[f64], v: &[f64], r: &[f64]| -> f64 {
            let s = predict_csr(&csr, &field_ids, w0, w, v, r, 2, 2);
            -((sigmoid(s[0])).ln() + (1.0 - sigmoid(s[1])).ln())
        };
        let before = loss(w0, &w, &v, &r);
        let orders: Vec<i64> = (0..30).flat_map(|_| [0i64, 1]).collect();
        let (mut a0, mut aw, mut av) = (0.0, vec![0.0; 2], vec![0.0; 2 * 2]);
        let mut acc_r = vec![0.0; 4];
        let (mut ab, mut fb) = (AdamBuf::new(false, 2, 4), FtrlBuf::new(false, 2, 4));
        let mut empty: [Vec<f64>; 5] = Default::default();
        let [m, s, t, z, nn] = &mut empty;
        let rst = GroupStateMut { acc: &mut acc_r, m, s, t, z, n: nn };
        fit_csr(
            &csr, &y, &[1.0, 1.0], &field_ids, &mut w0, &mut w, &mut v, &mut r,
            &mut a0, &mut aw, &mut av, ab.view(), fb.view(), rst, 2, 2,
            Loss::Logistic, Optimizer::Adagrad, 0.1, 0.0, 0.0, 0.0, 0.0, 2, 1, 1, &orders,
        );
        assert!(loss(w0, &w, &v, &r) < 0.5 * before);
    }
}
