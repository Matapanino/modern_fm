//! FFM kernels (docs/math_spec.md, docs/optimization_spec.md).
//!
//! y_hat = w0 + sum_i w_i x_i + sum_{i<j} <V[i, f_j], V[j, f_i]> x_i x_j
//!
//! O(z^2 k) per row in the number of nonzeros z; there is no FM-style
//! factorization for FFM.

use std::ops::Range;

use crate::data::{CsrView, Rows};
use crate::optimizer::{
    block_len, kernel, step_blocks, AdamStateMut, FtrlStateMut, Hyper, Loss, McState, Optimizer,
};
use crate::train::{dot, fit_batches, Family, ParamsMut, RowLoss, Target};

/// Score one row given its nonzero (index, value) pairs.
/// `v` is row-major (n_features, n_fields, k).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ffm_score_row(
    indices: &[usize],
    values: &[f64],
    field_ids: &[i64],
    w0: f64,
    w: &[f64],
    v: &[f64],
    n_fields: usize,
    k: usize,
) -> f64 {
    let mut s = w0;
    for (&i, &x) in indices.iter().zip(values) {
        s += w[i] * x;
    }
    for a in 0..indices.len() {
        let (i, xi) = (indices[a], values[a]);
        let fi = field_ids[i] as usize;
        for b in (a + 1)..indices.len() {
            let (j, xj) = (indices[b], values[b]);
            let fj = field_ids[j] as usize;
            let vi = &v[(i * n_fields + fj) * k..][..k];
            let vj = &v[(j * n_fields + fi) * k..][..k];
            s += dot(vi, vj) * xi * xj;
        }
    }
    s
}

kernel! {
    fn score_rows<K>[k](
        rows: &Rows<'_>, start: usize, out: &mut [f64], field_ids: &[i64], w0: f64, w: &[f64],
        v: &[f64], n_fields: usize, k: usize,
    ) {
        let k = block_len::<K>(k);
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        for (p, out) in out.iter_mut().enumerate() {
            let values = rows.read(start + p, &mut idx, &mut val);
            *out = ffm_score_row(&idx, values, field_ids, w0, w, v, n_fields, k);
        }
    }
}

/// FFM prediction for `n_rows` rows. The result does not depend on `n_jobs`.
#[allow(clippy::too_many_arguments)]
pub fn predict(
    rows: &Rows<'_>,
    n_rows: usize,
    field_ids: &[i64],
    w0: f64,
    w: &[f64],
    v: &[f64],
    n_fields: usize,
    k: usize,
    n_jobs: usize,
) -> Vec<f64> {
    rows.predict(n_rows, n_jobs, |z| z * z * k, |start, out| {
        score_rows(rows, start, out, field_ids, w0, w, v, n_fields, k)
    })
}

/// Per-FFM mini-batch gradient scratch (docs/optimization_spec.md, "Mini-batch").
///
/// Accumulates one batch's data-gradients from the frozen parameters — `g_w0`,
/// `gw[i]` (linear), and `gv` per touched (feature, field) slot — then `flush`
/// applies one update per touched coordinate with the batch-mean gradient plus
/// lazy L2. `gv` and the slot index are laid out exactly like `v`.
///
/// `pub(crate)` (fields included) so the CUDA training path can load a
/// device-accumulated batch into the same buffers and reuse `flush` — the
/// optimizer semantics live in exactly one place.
pub(crate) struct FfmGradAccum {
    pub(crate) g_w0: f64,
    pub(crate) gw: Vec<f64>,             // n_features
    pub(crate) gv: Vec<f64>,             // n_features * n_fields * k (indexed like v)
    pub(crate) touched_feat: Vec<usize>,
    pub(crate) seen_feat: Vec<bool>,     // n_features
    pub(crate) touched_slot: Vec<usize>, // slot = feature * n_fields + field
    pub(crate) seen_slot: Vec<bool>,     // n_features * n_fields
    features: Range<usize>,              // the n_features features it covers
    first: bool,                         // whether the bias belongs to it
}

impl FfmGradAccum {
    #[cfg(all(feature = "cuda-backend", not(target_os = "macos")))]
    pub(crate) fn new(n_features: usize, n_fields: usize, k: usize) -> Self {
        Self::for_range(0..n_features, true, n_fields, k)
    }

    /// For one range of features; `first` adds the bias.
    fn for_range(features: Range<usize>, first: bool, n_fields: usize, k: usize) -> Self {
        let n_features = features.len();
        Self {
            g_w0: 0.0,
            gw: vec![0.0; n_features],
            gv: vec![0.0; n_features * n_fields * k],
            touched_feat: Vec::new(),
            seen_feat: vec![false; n_features],
            touched_slot: Vec::new(),
            seen_slot: vec![false; n_features * n_fields],
            features,
            first,
        }
    }

    /// Add one row's data-gradient (`g` = dL/ds, already weighted) for the covered
    /// features, reading the frozen factors `v` of all features. `idx` are the row's
    /// (usize) feature ids.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn add_row(
        &mut self,
        idx: &[usize],
        values: &[f64],
        field_ids: &[i64],
        g: f64,
        v: &[f64],
        n_fields: usize,
        k: usize,
    ) {
        if self.first {
            self.g_w0 += g;
        }
        for (a, (&i, &xi)) in idx.iter().zip(values).enumerate() {
            if !self.features.contains(&i) {
                continue;
            }
            let (at, fi) = (i - self.features.start, field_ids[i] as usize);
            if !self.seen_feat[at] {
                self.seen_feat[at] = true;
                self.touched_feat.push(at);
            }
            self.gw[at] += g * xi;
            for (b, (&j, &xj)) in idx.iter().zip(values).enumerate() {
                if a == b {
                    continue;
                }
                // The same rounding for both ends of a pair.
                let coef = if a < b { g * xi * xj } else { g * xj * xi };
                let slot = at * n_fields + field_ids[j] as usize;
                add_scaled(&mut self.gv[slot * k..][..k], coef, &v[(j * n_fields + fi) * k..][..k]);
                if !self.seen_slot[slot] {
                    self.seen_slot[slot] = true;
                    self.touched_slot.push(slot);
                }
            }
        }
    }

    /// Apply one update per touched coordinate (w0, then w, then V slots), then
    /// clear the touched entries back to zero so the buffers are reusable.
    fn apply(&mut self, p: &mut ParamsMut<'_>, bsz: f64, k: usize, h: &Hyper) {
        if self.first {
            p.step_w0(self.g_w0, bsz, h);
            self.g_w0 = 0.0;
        }
        step_blocks(
            &self.touched_feat, p.w, &mut self.gw, bsz, h.l1_linear, h.l2_linear, &mut p.w_st, 1,
            h.lr, h.opt,
        );
        step_blocks(
            &self.touched_slot, p.v, &mut self.gv, bsz, h.l1_factors, h.l2_factors, &mut p.v_st, k,
            h.lr, h.opt,
        );
        for &i in &self.touched_feat {
            self.seen_feat[i] = false;
        }
        self.touched_feat.clear();
        for &slot in &self.touched_slot {
            self.seen_slot[slot] = false;
        }
        self.touched_slot.clear();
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
        acc_w0: &mut f64,
        acc_w: &mut [f64],
        acc_v: &mut [f64],
        adam: &mut AdamStateMut<'_>,
        ftrl: &mut FtrlStateMut<'_>,
        k: usize,
        opt: Optimizer,
        lr: f64,
        l1_linear: f64,
        l2_linear: f64,
        l1_factors: f64,
        l2_factors: f64,
    ) {
        let h = Hyper { opt, lr, l1_linear, l2_linear, l1_factors, l2_factors };
        self.apply(&mut ParamsMut::new(w0, w, v, acc_w0, acc_w, acc_v, adam, ftrl), bsz, k, &h);
    }
}

/// Add `coef * v` to `grad`.
#[inline(always)]
fn add_scaled(grad: &mut [f64], coef: f64, v: &[f64]) {
    for (g, x) in grad.iter_mut().zip(v) {
        *g += coef * x;
    }
}

kernel! {
    /// Per-row training (batch_size = 1) of one model per class, for rows that list
    /// no column twice: the same result as a one-row batch. The gradient scratch is
    /// local to the row, (nonzeros, n_fields, k), instead of as large as V.
    fn fit_rows<K>[k](
        csr: &CsrView<'_>, row_orders: &[i64], loss: &RowLoss<'_>, field_ids: &[i64],
        models: &mut [ParamsMut<'_>], n_fields: usize, k: usize, h: &Hyper,
    ) {
        let k = block_len::<K>(k);
        let mut s = vec![0.0; models.len()];
        let (mut idx, mut fields): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let (mut grad, mut seen): (Vec<f64>, Vec<bool>) = (Vec::new(), Vec::new());
        for &r in row_orders {
            let (indices, values) = csr.row(r as usize);
            let z = indices.len();
            idx.clear();
            idx.extend(indices.iter().map(|&i| i as usize));
            fields.clear();
            fields.extend(idx.iter().map(|&i| field_ids[i] as usize));
            if seen.len() < z * n_fields {
                seen.resize(z * n_fields, false);
                grad.resize(z * n_fields * k, 0.0);
            }
            for (s, p) in s.iter_mut().zip(models.iter()) {
                *s = ffm_score_row(&idx, values, field_ids, p.w0[0], p.w, p.v, n_fields, k);
            }
            loss.grad(r as usize, &mut s);
            for (&g, p) in s.iter().zip(models.iter_mut()) {
                for a in 0..z {
                    for b in (a + 1)..z {
                        let coef = g * values[a] * values[b];
                        let (slot_a, slot_b) = (a * n_fields + fields[b], b * n_fields + fields[a]);
                        let va = &p.v[(idx[a] * n_fields + fields[b]) * k..][..k];
                        let vb = &p.v[(idx[b] * n_fields + fields[a]) * k..][..k];
                        add_scaled(&mut grad[slot_a * k..][..k], coef, vb);
                        add_scaled(&mut grad[slot_b * k..][..k], coef, va);
                        seen[slot_a] = true;
                        seen[slot_b] = true;
                    }
                }
                p.step_w0(g, 1.0, h);
                for a in 0..z {
                    p.step_w(idx[a], g * values[a], h);
                    for f in 0..n_fields {
                        let slot = a * n_fields + f;
                        if seen[slot] {
                            let grad = &mut grad[slot * k..][..k];
                            p.step_v((idx[a] * n_fields + f) * k, grad, h);
                            grad.fill(0.0);
                            seen[slot] = false;
                        }
                    }
                }
            }
        }
    }
}

/// Train an FFM in place (squared or logistic loss; docs/optimization_spec.md).
///
/// Mirrors `_reference_train.ffm_fit_reference`: each epoch's `n_rows` entries
/// in `row_orders` are consumed in `batch_size` chunks; scores come from the
/// frozen batch-start parameters, V gradients are accumulated per touched
/// (feature, field) slot over all pairs, averaged over the batch, and applied
/// once per slot; lazy L2; update order w0 -> w -> V. batch_size=1 is the
/// per-row path. Up to `n_jobs` (>= 1) threads share a batch (see `fit_batches`),
/// which does not change the result. y is 0/1.
///
/// `adam`/`ftrl` hold the per-coordinate optimizer state: kernel-local
/// (`AdamBuf`/`FtrlBuf`) for a single all-epochs call, or caller-provided
/// backing round-tripped across epoch-driven early-stopping calls.
#[allow(clippy::too_many_arguments)]
pub fn fit_csr(
    csr: &CsrView,
    y: &[f64],
    sample_weight: &[f64],
    field_ids: &[i64],
    w0: &mut f64,
    w: &mut [f64],
    v: &mut [f64],
    acc_w0: &mut f64,
    acc_w: &mut [f64],
    acc_v: &mut [f64],
    mut adam: AdamStateMut<'_>,
    mut ftrl: FtrlStateMut<'_>,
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
    if batch_size == 1 && csr.rows_are_unique(n) {
        let models = std::slice::from_mut(&mut p);
        return fit_rows(csr, row_orders, &loss, field_ids, models, n_fields, k, &h);
    }
    let (ffm, models) = (Ffm { field_ids, n_fields, k }, std::slice::from_mut(&mut p));
    let row_cost = csr.mean_nnz().pow(2) * k;
    fit_batches(&ffm, csr, &loss, models, &h, row_cost, n_rows, batch_size, n_jobs, row_orders);
}

/// The FFM in the mini-batch loop.
struct Ffm<'a> {
    field_ids: &'a [i64],
    n_fields: usize,
    k: usize,
}

kernel! {
    fn score_block<K>[k](
        csr: &CsrView<'_>, rows: &[i64], loss: &RowLoss<'_>, field_ids: &[i64], n_fields: usize,
        models: &[ParamsMut<'_>], g: &mut [f64], k: usize,
    ) {
        let k = block_len::<K>(k);
        let mut idx: Vec<usize> = Vec::new();
        for (&r, g) in rows.iter().zip(g.chunks_exact_mut(models.len())) {
            let (indices, values) = csr.row(r as usize);
            idx.clear();
            idx.extend(indices.iter().map(|&i| i as usize));
            for (g, p) in g.iter_mut().zip(models) {
                *g = ffm_score_row(&idx, values, field_ids, p.w0[0], p.w, p.v, n_fields, k);
            }
            loss.grad(r as usize, g);
        }
    }
}

kernel! {
    fn add_block<K>[k](
        csr: &CsrView<'_>, rows: &[i64], c: usize, n_classes: usize, field_ids: &[i64],
        n_fields: usize, v: &[f64], g: &[f64], acc: &mut FfmGradAccum, k: usize,
    ) {
        let k = block_len::<K>(k);
        let mut idx: Vec<usize> = Vec::new();
        for (b, &r) in rows.iter().enumerate() {
            let (indices, values) = csr.row(r as usize);
            idx.clear();
            idx.extend(indices.iter().map(|&i| i as usize));
            acc.add_row(&idx, values, field_ids, g[b * n_classes + c], v, n_fields, k);
        }
    }
}

impl Family for Ffm<'_> {
    type Acc = FfmGradAccum;

    fn acc(&self, features: Range<usize>, first: bool) -> FfmGradAccum {
        FfmGradAccum::for_range(features, first, self.n_fields, self.k)
    }

    fn kept(&self) -> usize {
        0
    }

    fn score(
        &self, csr: &CsrView, rows: &[i64], loss: &RowLoss<'_>, models: &[ParamsMut<'_>],
        g: &mut [f64], _kept: &mut [f64],
    ) {
        score_block(csr, rows, loss, self.field_ids, self.n_fields, models, g, self.k);
    }

    fn add(
        &self, csr: &CsrView, rows: &[i64], c: usize, n_classes: usize, model: &ParamsMut<'_>,
        g: &[f64], _kept: &[f64], acc: &mut FfmGradAccum,
    ) {
        add_block(csr, rows, c, n_classes, self.field_ids, self.n_fields, model.v, g, acc, self.k);
    }

    fn apply(&self, acc: &mut FfmGradAccum, p: &mut ParamsMut<'_>, bsz: f64, h: &Hyper) {
        acc.apply(p, bsz, self.k, h);
    }
}

/// Train a multiclass (softmax) FFM in place (docs/optimization_spec.md).
///
/// Mirrors `_reference_train.ffm_fit_multiclass_reference`: one FFM per class,
/// coupled only through the softmax gradient `sample_weight * (p_c - target_c)`
/// (label smoothing as in the FM multiclass kernel). `w0` is (C,), `w` is
/// row-major (C, n_features), `v` is row-major (C, n_features, n_fields, k); `y`
/// holds class indices in [0, n_classes). `n_jobs` and `st` as in
/// `fm::fit_multiclass_csr`.
#[allow(clippy::too_many_arguments)]
pub fn fit_multiclass_csr(
    csr: &CsrView,
    y: &[i64],
    sample_weight: &[f64],
    field_ids: &[i64],
    w0: &mut [f64],
    w: &mut [f64],
    v: &mut [f64],
    st: McState<'_>,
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
    let mut models = st.split(w0, w, v, n, n * n_fields * k);
    if batch_size == 1 && csr.rows_are_unique(n) {
        return fit_rows(csr, row_orders, &loss, field_ids, &mut models, n_fields, k, &h);
    }
    let ffm = Ffm { field_ids, n_fields, k };
    let row_cost = csr.mean_nnz().pow(2) * k;
    fit_batches(
        &ffm, csr, &loss, &mut models, &h, row_cost, n_rows, batch_size, n_jobs, row_orders,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::sigmoid;

    #[allow(clippy::too_many_arguments)]
    fn predict_dense(x: &[f64], n_rows: usize, n_features: usize, field_ids: &[i64], w0: f64, w: &[f64], v: &[f64], n_fields: usize, k: usize) -> Vec<f64> {
        predict(&Rows::Dense { x, n_features }, n_rows, field_ids, w0, w, v, n_fields, k, 1)
    }

    fn predict_csr(csr: &CsrView, field_ids: &[i64], w0: f64, w: &[f64], v: &[f64], n_fields: usize, k: usize) -> Vec<f64> {
        predict(&Rows::Csr(csr), csr.n_rows(), field_ids, w0, w, v, n_fields, k, 1)
    }

    #[test]
    fn tiny_hand_computed_example() {
        // Mirror of tests/test_ffm_correctness.py::test_tiny_hand_computed_example:
        // 3 features, 2 fields, k = 2, f = (0, 0, 1), x = (1, 2, 3), w0 = 0, w = 0.
        // pairs: (0,1) -> 2, (0,2) -> 1.5, (1,2) -> 6; total 9.5
        let mut v = vec![0.0; 3 * 2 * 2];
        let set = |v: &mut Vec<f64>, i: usize, g: usize, vals: [f64; 2]| {
            v[(i * 2 + g) * 2] = vals[0];
            v[(i * 2 + g) * 2 + 1] = vals[1];
        };
        set(&mut v, 0, 0, [1.0, 0.0]);
        set(&mut v, 0, 1, [0.0, 1.0]);
        set(&mut v, 1, 0, [1.0, 1.0]);
        set(&mut v, 1, 1, [2.0, 0.0]);
        set(&mut v, 2, 0, [0.5, 0.5]);
        set(&mut v, 2, 1, [1.0, -1.0]);
        let field_ids = [0i64, 0, 1];
        let x = vec![1.0, 2.0, 3.0];
        let out = predict_dense(&x, 1, 3, &field_ids, 0.0, &[0.0; 3], &v, 2, 2);
        assert!((out[0] - 9.5).abs() < 1e-12);
    }

    #[test]
    fn single_nonzero_has_no_pairwise() {
        let x = vec![0.0, -1.5, 0.0];
        let w = [0.0, 2.0, 0.0];
        let v = vec![7.0; 3 * 2 * 2]; // values must not matter
        let out = predict_dense(&x, 1, 3, &[0, 1, 1], 0.5, &w, &v, 2, 2);
        assert!((out[0] - (0.5 + 2.0 * -1.5)).abs() < 1e-12);
    }

    #[test]
    fn training_decreases_logistic_loss() {
        // Two rows, two features in different fields; y = (1, 0).
        let indptr = [0i64, 2, 4];
        let indices = [0i64, 1, 0, 1];
        let data = [1.0, 1.0, 1.0, -1.0];
        let csr = CsrView::new(&indptr, &indices, &data, 2).unwrap();
        let field_ids = [0i64, 1];
        let y = [1.0, 0.0];
        let (mut w0, mut w) = (0.0, vec![0.0; 2]);
        let mut v = vec![0.01; 2 * 2 * 2];
        let loss = |w0: f64, w: &[f64], v: &[f64]| -> f64 {
            let s = predict_csr(&csr, &field_ids, w0, w, v, 2, 2);
            -((sigmoid(s[0])).ln() + (1.0 - sigmoid(s[1])).ln())
        };
        let before = loss(w0, &w, &v);
        let orders: Vec<i64> = (0..30).flat_map(|_| [0i64, 1]).collect();
        let (mut a0, mut aw, mut av) = (0.0, vec![0.0; 2], vec![0.0; 2 * 2 * 2]);
        let (mut ab, mut fb) = (
            crate::optimizer::AdamBuf::new(false, 2, 2 * 2 * 2),
            crate::optimizer::FtrlBuf::new(false, 2, 2 * 2 * 2),
        );
        fit_csr(
            &csr, &y, &[1.0, 1.0], &field_ids, &mut w0, &mut w, &mut v,
            &mut a0, &mut aw, &mut av, ab.view(), fb.view(), 2, 2,
            Loss::Logistic, Optimizer::Adagrad, 0.1, 0.0, 0.0, 0.0, 0.0, 2, 1, 1, &orders,
        );
        assert!(loss(w0, &w, &v) < 0.5 * before);
    }
}
