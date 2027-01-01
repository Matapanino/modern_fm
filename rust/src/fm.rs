//! FM kernels (docs/math_spec.md, docs/optimization_spec.md).
//!
//! y_hat = w0 + sum_i w_i x_i
//!       + 0.5 * sum_f [(sum_i v_{i,f} x_i)^2 - sum_i v_{i,f}^2 x_i^2]

use std::ops::Range;

use crate::data::{CsrView, Rows};
use crate::optimizer::{
    block_len, kernel, step_blocks, AdamStateMut, FtrlStateMut, Hyper, Loss, McState, Optimizer,
};
use crate::train::{add_factors, dot, fit_batches, Family, ParamsMut, RowLoss, Target};

/// Score one row given its nonzero (index, value) pairs.
/// `v` is row-major (n_features, k).
#[inline(always)]
fn fm_score_row(
    indices: &[usize],
    values: &[f64],
    w0: f64,
    w: &[f64],
    v: &[f64],
    sum: &mut [f64],
    sum_sq: &mut [f64],
) -> f64 {
    let k = sum.len();
    let sum_sq = &mut sum_sq[..k];
    let mut s = w0;
    sum.fill(0.0);
    sum_sq.fill(0.0);
    for (&i, &x) in indices.iter().zip(values) {
        s += w[i] * x;
        let vi = &v[i * k..(i + 1) * k];
        for f in 0..k {
            let vx = vi[f] * x;
            sum[f] += vx;
            sum_sq[f] += vx * vx;
        }
    }
    let pairwise: f64 = (0..k).map(|f| sum[f] * sum[f] - sum_sq[f]).sum();
    s + 0.5 * pairwise
}

kernel! {
    fn score_rows<K>[k](
        rows: &Rows<'_>, start: usize, out: &mut [f64], w0: f64, w: &[f64], v: &[f64], k: usize,
    ) {
        let k = block_len::<K>(k);
        let (mut sum, mut sum_sq) = (vec![0.0; k], vec![0.0; k]);
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        for (p, out) in out.iter_mut().enumerate() {
            let values = rows.read(start + p, &mut idx, &mut val);
            *out = fm_score_row(&idx, values, w0, w, v, &mut sum[..k], &mut sum_sq);
        }
    }
}

/// FM prediction for `n_rows` rows. The result does not depend on `n_jobs`.
pub fn predict(
    rows: &Rows<'_>, n_rows: usize, w0: f64, w: &[f64], v: &[f64], k: usize, n_jobs: usize,
) -> Vec<f64> {
    rows.predict(n_rows, n_jobs, |z| z * k, |start, out| score_rows(rows, start, out, w0, w, v, k))
}

/// Score one CSR row from pre-update params, filling `cache[f] = sum_i v_{i,f} x_i`.
#[inline(always)]
fn train_score_row(
    indices: &[i64],
    values: &[f64],
    w0: f64,
    w: &[f64],
    v: &[f64],
    cache: &mut [f64],
) -> f64 {
    let k = cache.len();
    cache.fill(0.0);
    let (mut s, mut sq) = (w0, [0.0; 4]);
    for (&i, &x) in indices.iter().zip(values) {
        let i = i as usize;
        s += w[i] * x;
        add_factors(cache, &v[i * k..][..k], x, &mut sq);
    }
    s + 0.5 * (dot(cache, cache) - sq.iter().sum::<f64>())
}

/// Per-FM mini-batch gradient scratch (docs/optimization_spec.md, "Mini-batch").
///
/// Accumulates one batch's data-gradients from the frozen batch-start
/// parameters — `g_w0` (bias), `gw[i]` (linear), `gv[i*k+f]` (factors) — over
/// the touched features, then `flush` applies one update per touched coordinate
/// with the batch-mean gradient plus lazy L2. Sized for one FM (one class in
/// the multiclass kernel); backing arrays stay zero between batches because
/// `flush` clears exactly the touched entries.
///
/// `pub(crate)` (fields included) so the CUDA training path can load a
/// device-accumulated batch into the same buffers and reuse `flush` — the
/// optimizer semantics live in exactly one place.
pub(crate) struct FmGradAccum {
    pub(crate) g_w0: f64,
    pub(crate) gw: Vec<f64>,        // n_features
    pub(crate) gv: Vec<f64>,        // n_features * k
    pub(crate) touched: Vec<usize>, // features touched this batch
    pub(crate) seen: Vec<bool>,     // membership flag for `touched`, n_features
    features: Range<usize>,         // the n_features features it covers
    first: bool,                    // whether the bias belongs to it
}

impl FmGradAccum {
    #[cfg(all(feature = "cuda-backend", not(target_os = "macos")))]
    pub(crate) fn new(n_features: usize, k: usize) -> Self {
        Self::for_range(0..n_features, true, k)
    }

    /// For one range of features; `first` adds the bias.
    fn for_range(features: Range<usize>, first: bool, k: usize) -> Self {
        let n_features = features.len();
        Self {
            g_w0: 0.0,
            gw: vec![0.0; n_features],
            gv: vec![0.0; n_features * k],
            touched: Vec::new(),
            seen: vec![false; n_features],
            features,
            first,
        }
    }

    /// Add one row's data-gradient (`g` = dL/ds, already weighted) for the covered
    /// features, reading their frozen factors `v` (of all features) and the row's
    /// factor-sum `cache` from `train_score_row`.
    #[inline(always)]
    fn add_row(&mut self, indices: &[i64], values: &[f64], g: f64, cache: &[f64], v: &[f64]) {
        let k = cache.len();
        if self.first {
            self.g_w0 += g;
        }
        for (&i, &x) in indices.iter().zip(values) {
            let i = i as usize;
            if !self.features.contains(&i) {
                continue;
            }
            let at = i - self.features.start;
            if !self.seen[at] {
                self.seen[at] = true;
                self.touched.push(at);
            }
            self.gw[at] += g * x;
            let (gv, vi) = (&mut self.gv[at * k..][..k], &v[i * k..][..k]);
            for f in 0..k {
                gv[f] += g * (x * cache[f] - vi[f] * x * x);
            }
        }
    }

    /// Apply one update per touched coordinate (w0, then w, then V), then clear the
    /// touched entries back to zero so the buffers are reusable.
    fn apply(&mut self, p: &mut ParamsMut<'_>, bsz: f64, k: usize, h: &Hyper) {
        if self.first {
            p.step_w0(self.g_w0, bsz, h);
            self.g_w0 = 0.0;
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

kernel! {
    /// Per-row training (batch_size = 1) of one model per class, for rows that list
    /// no column twice. A coordinate's gradient then depends only on its own old
    /// value, the row's loss gradient and the factor sums, so each row updates the
    /// parameters in place: the same result as a one-row batch without its scratch.
    fn fit_rows<K>[k](
        csr: &CsrView<'_>, row_orders: &[i64], loss: &RowLoss<'_>, models: &mut [ParamsMut<'_>],
        k: usize, h: &Hyper,
    ) {
        let k = block_len::<K>(k);
        let mut s = vec![0.0; models.len()];
        let (mut caches, mut grad) = (vec![0.0; models.len() * k], vec![0.0; k]);
        let grad = &mut grad[..k];
        for &r in row_orders {
            let (indices, values) = csr.row(r as usize);
            for (c, p) in models.iter().enumerate() {
                s[c] = train_score_row(
                    indices, values, p.w0[0], p.w, p.v, &mut caches[c * k..][..k],
                );
            }
            loss.grad(r as usize, &mut s);
            for (c, p) in models.iter_mut().enumerate() {
                let (g, cache) = (s[c], &caches[c * k..][..k]);
                p.step_w0(g, 1.0, h);
                for (&i, &x) in indices.iter().zip(values) {
                    let i = i as usize;
                    p.step_w(i, g * x, h);
                    let vi = &p.v[i * k..(i + 1) * k];
                    for f in 0..k {
                        grad[f] = g * (x * cache[f] - vi[f] * x * x);
                    }
                    p.step_v(i * k, grad, h);
                }
            }
        }
    }
}

/// Train an FM in place (docs/optimization_spec.md).
///
/// Mirrors `_reference_train.fm_fit_reference`: each epoch's `n_rows` entries in
/// `row_orders` are consumed in `batch_size` chunks; scores come from the frozen
/// batch-start parameters, data-gradients are averaged over the batch, and each
/// touched coordinate is updated once (lazy L2). batch_size=1 is the per-row SGD
/// path. Up to `n_jobs` (>= 1) threads share a batch (see `fit_batches`), which does
/// not change the result.
///
/// `adam`/`ftrl` hold the per-coordinate optimizer state: kernel-local
/// (`AdamBuf`/`FtrlBuf`) for a single all-epochs call, or caller-provided
/// backing round-tripped across epoch-driven early-stopping calls.
#[allow(clippy::too_many_arguments)]
pub fn fit_csr(
    csr: &CsrView,
    y: &[f64],
    sample_weight: &[f64],
    w0: &mut f64,
    w: &mut [f64],
    v: &mut [f64],
    acc_w0: &mut f64,
    acc_w: &mut [f64],
    acc_v: &mut [f64],
    mut adam: AdamStateMut<'_>,
    mut ftrl: FtrlStateMut<'_>,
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
        return fit_rows(csr, row_orders, &loss, std::slice::from_mut(&mut p), k, &h);
    }
    let row_cost = csr.mean_nnz() * k;
    let models = std::slice::from_mut(&mut p);
    fit_batches(&Fm { k }, csr, &loss, models, &h, row_cost, n_rows, batch_size, n_jobs, row_orders);
}

/// The FM in the mini-batch loop. `kept` holds the factor sums of the row.
struct Fm {
    k: usize,
}

kernel! {
    fn score_block<K>[k](
        csr: &CsrView<'_>, rows: &[i64], loss: &RowLoss<'_>, models: &[ParamsMut<'_>],
        g: &mut [f64], caches: &mut [f64], k: usize,
    ) {
        let (k, n_classes) = (block_len::<K>(k), models.len());
        for (b, &r) in rows.iter().enumerate() {
            let (indices, values) = csr.row(r as usize);
            let g = &mut g[b * n_classes..][..n_classes];
            for (c, p) in models.iter().enumerate() {
                let cache = &mut caches[(b * n_classes + c) * k..][..k];
                g[c] = train_score_row(indices, values, p.w0[0], p.w, p.v, cache);
            }
            loss.grad(r as usize, g);
        }
    }
}

kernel! {
    fn add_block<K>[k](
        csr: &CsrView<'_>, rows: &[i64], c: usize, n_classes: usize, v: &[f64], g: &[f64],
        caches: &[f64], acc: &mut FmGradAccum, k: usize,
    ) {
        let k = block_len::<K>(k);
        for (b, &r) in rows.iter().enumerate() {
            let (indices, values) = csr.row(r as usize);
            let at = b * n_classes + c;
            acc.add_row(indices, values, g[at], &caches[at * k..][..k], v);
        }
    }
}

impl Family for Fm {
    type Acc = FmGradAccum;

    fn acc(&self, features: Range<usize>, first: bool) -> FmGradAccum {
        FmGradAccum::for_range(features, first, self.k)
    }

    fn kept(&self) -> usize {
        self.k
    }

    fn score(
        &self, csr: &CsrView, rows: &[i64], loss: &RowLoss<'_>, models: &[ParamsMut<'_>],
        g: &mut [f64], kept: &mut [f64],
    ) {
        score_block(csr, rows, loss, models, g, kept, self.k);
    }

    fn add(
        &self, csr: &CsrView, rows: &[i64], c: usize, n_classes: usize, model: &ParamsMut<'_>,
        g: &[f64], kept: &[f64], acc: &mut FmGradAccum,
    ) {
        add_block(csr, rows, c, n_classes, model.v, g, kept, acc, self.k);
    }

    fn apply(&self, acc: &mut FmGradAccum, p: &mut ParamsMut<'_>, bsz: f64, h: &Hyper) {
        acc.apply(p, bsz, self.k, h);
    }
}

/// Train a multiclass (softmax) FM in place (docs/optimization_spec.md).
///
/// Mirrors `_reference_train.fm_fit_multiclass_reference`: one FM per class,
/// coupled only through the softmax gradient `sample_weight * (p_c - target_c)`,
/// with label smoothing. `w0` is (C,), `w` is row-major (C, n_features), `v` is
/// row-major (C, n_features, k); `y` holds class indices in [0, n_classes).
/// `n_jobs` as in `fit_csr`. `st` holds the per-class optimizer state (AdaGrad
/// accumulators + Adam/FTRL per-coordinate state): kernel-local for a single
/// all-epochs call, or caller-provided backing round-tripped across epoch-driven
/// early-stopping calls.
#[allow(clippy::too_many_arguments)]
pub fn fit_multiclass_csr(
    csr: &CsrView,
    y: &[i64],
    sample_weight: &[f64],
    w0: &mut [f64],
    w: &mut [f64],
    v: &mut [f64],
    st: McState<'_>,
    n_features: usize,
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
    let mut models = st.split(w0, w, v, n, n * k);
    if batch_size == 1 && csr.rows_are_unique(n) {
        return fit_rows(csr, row_orders, &loss, &mut models, k, &h);
    }
    let row_cost = csr.mean_nnz() * k;
    fit_batches(
        &Fm { k }, csr, &loss, &mut models, &h, row_cost, n_rows, batch_size, n_jobs, row_orders,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::{AdamBuf, FtrlBuf, McBuf};

    #[allow(clippy::too_many_arguments)]
    fn predict_dense(x: &[f64], n_rows: usize, n_features: usize, w0: f64, w: &[f64], v: &[f64], k: usize) -> Vec<f64> {
        predict(&Rows::Dense { x, n_features }, n_rows, w0, w, v, k, 1)
    }

    /// Naive O(z^2 k) pairwise sum, the math_spec definition.
    fn fm_naive(indices: &[usize], values: &[f64], w0: f64, w: &[f64], v: &[f64], k: usize) -> f64 {
        let mut s = w0;
        for (&i, &x) in indices.iter().zip(values) {
            s += w[i] * x;
        }
        for a in 0..indices.len() {
            for b in (a + 1)..indices.len() {
                let (i, j) = (indices[a], indices[b]);
                let dot: f64 = (0..k).map(|f| v[i * k + f] * v[j * k + f]).sum();
                s += dot * values[a] * values[b];
            }
        }
        s
    }

    #[test]
    fn fast_matches_naive() {
        // x = (2, 3), v_0 = (1, 0), v_1 = (1, 1), w = (0.5, -1), w0 = 0.25 -> 4.25
        let (w0, w, v, k) = (0.25, vec![0.5, -1.0], vec![1.0, 0.0, 1.0, 1.0], 2);
        let x = vec![2.0, 3.0];
        let out = predict_dense(&x, 1, 2, w0, &w, &v, k);
        assert!((out[0] - 4.25).abs() < 1e-12);
        let naive = fm_naive(&[0, 1], &[2.0, 3.0], w0, &w, &v, k);
        assert!((out[0] - naive).abs() < 1e-12);
    }

    #[test]
    fn zero_row_is_bias() {
        let out = predict_dense(&[0.0, 0.0, 0.0], 1, 3, 1.5, &[1.0; 3], &[1.0; 6], 2);
        assert_eq!(out[0], 1.5);
    }

    #[test]
    fn one_sgd_step_hand_computed() {
        // Single feature x=1, y=1, k=1, V=0, logistic SGD with lr=1:
        // s=0, g=sigmoid(0)-1=-0.5 -> w0=0.5, w=0.5; V grad is 0 (cache=0, v=0).
        let indptr = [0i64, 1];
        let indices = [0i64];
        let data = [1.0];
        let csr = CsrView::new(&indptr, &indices, &data, 1).unwrap();
        let (mut w0, mut w, mut v) = (0.0, vec![0.0], vec![0.0]);
        let (mut a0, mut aw, mut av) = (0.0, vec![0.0], vec![0.0]);
        let (mut ab, mut fb) = (AdamBuf::new(false, 1, 1), FtrlBuf::new(false, 1, 1));
        fit_csr(
            &csr, &[1.0], &[1.0], &mut w0, &mut w, &mut v, &mut a0, &mut aw, &mut av,
            ab.view(), fb.view(), 1,
            Loss::Logistic, Optimizer::Sgd, 1.0, 0.0, 0.0, 0.0, 0.0, 1, 1, 1, &[0],
        );
        assert!((w0 - 0.5).abs() < 1e-15);
        assert!((w[0] - 0.5).abs() < 1e-15);
        assert_eq!(v[0], 0.0);
    }

    #[test]
    fn adam_one_step_hand_computed() {
        // Same setup as one_sgd_step but Adam, lr=1: g=sigmoid(0)-1=-0.5.
        // t=1 -> m_hat=g, v_hat=g^2, step=lr*g/(|g|+eps) ~= -1, so w0,w ~= +1.
        // V gradient is 0 (cache=0), so V stays exactly 0.
        let indptr = [0i64, 1];
        let indices = [0i64];
        let data = [1.0];
        let csr = CsrView::new(&indptr, &indices, &data, 1).unwrap();
        let (mut w0, mut w, mut v) = (0.0, vec![0.0], vec![0.0]);
        let (mut a0, mut aw, mut av) = (0.0, vec![0.0], vec![0.0]);
        let (mut ab, mut fb) = (AdamBuf::new(true, 1, 1), FtrlBuf::new(false, 1, 1));
        fit_csr(
            &csr, &[1.0], &[1.0], &mut w0, &mut w, &mut v, &mut a0, &mut aw, &mut av,
            ab.view(), fb.view(), 1,
            Loss::Logistic, Optimizer::Adam { beta1: 0.9, beta2: 0.999, eps: 1e-8 }, 1.0,
            0.0, 0.0, 0.0, 0.0, 1, 1, 1, &[0],
        );
        assert!((w0 - 1.0).abs() < 1e-6);
        assert!((w[0] - 1.0).abs() < 1e-6);
        assert_eq!(v[0], 0.0);
    }

    #[test]
    fn multiclass_one_sgd_step_hand_computed() {
        // 2 classes, 1 feature x=1, k=1, all params 0, y=class 0, eps=0, SGD lr=1.
        // logits=[0,0] -> p=[0.5,0.5]; g0=0.5-1=-0.5, g1=0.5-0=0.5.
        // w0 -= lr*g -> [0.5,-0.5]; w -= lr*(g*x) -> [0.5,-0.5]; V grad is 0 (cache=0).
        let indptr = [0i64, 1];
        let indices = [0i64];
        let data = [1.0];
        let csr = CsrView::new(&indptr, &indices, &data, 1).unwrap();
        let mut w0 = vec![0.0, 0.0];
        let mut w = vec![0.0, 0.0]; // (C=2, n=1)
        let mut v = vec![0.0, 0.0]; // (C=2, n=1, k=1)
        let mut mcb = McBuf::new(false, false, 2, 1, 1);
        fit_multiclass_csr(
            &csr, &[0], &[1.0], &mut w0, &mut w, &mut v, mcb.view(), 1, 1, Optimizer::Sgd, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 1, 1, 1, &[0],
        );
        assert!((w0[0] - 0.5).abs() < 1e-15);
        assert!((w0[1] + 0.5).abs() < 1e-15);
        assert!((w[0] - 0.5).abs() < 1e-15);
        assert!((w[1] + 0.5).abs() < 1e-15);
        assert_eq!(v[0], 0.0);
        assert_eq!(v[1], 0.0);
    }
}
