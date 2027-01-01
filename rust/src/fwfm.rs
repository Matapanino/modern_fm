//! FwFM kernels (docs/math_spec_fwfm.md).
//!
//! y_hat = w0 + sum_i w_i x_i + sum_{i<j} r_{f_i f_j} <v_i, v_j> x_i x_j
//!
//! `v` is FM-shaped row-major (n_features, k); `r` is row-major
//! (n_fields, n_fields) with only the upper triangle (incl. diagonal) read. The
//! nonzeros of a row are first summed per field, `S_a = sum_{i in a} v_i x_i`, which
//! turns the pairs of nonzeros into pairs of fields: O(z k + m^2 k) for a row of z
//! nonzeros in m fields.

use std::ops::Range;

use crate::data::{CsrView, Rows};
use crate::optimizer::{
    block_len, kernel, step_blocks, AdamStateMut, FtrlStateMut, GroupStateMut, Hyper, Loss,
    McGroupState, McState, Optimizer,
};
use crate::train::{
    add_factors, dot, fit_batches, split_off, Family, ParamsMut, RowLoss, Target,
};

/// One row's nonzeros grouped by field. For each of the `m` fields, `score` fills
/// `kept` with `S_a` (m * k values), with `sum_{b != a} r_ab S_b` (m * k) and with the
/// sum of `<v_i, v_j> x_i x_j` over the pairs inside the field (m).
struct FieldRow {
    idx: Vec<usize>,
    fields: Vec<usize>,   // the distinct fields, ascending
    counts: Vec<usize>,   // the nonzeros of each
    slots: Vec<usize>,    // for each nonzero, the position of its field in `fields`
    weights: Vec<f64>,    // scratch: one field's pair weights with the others
    position: Vec<usize>, // scratch, n_fields: field -> position in `fields`
}

/// `out = sum_b weights[b] * sums[b]`, four at a time to spare stores to `out`.
#[inline(always)]
fn weighted_sum(out: &mut [f64], weights: &[f64], sums: &[f64]) {
    let k = out.len();
    out.fill(0.0);
    let (w4, s4) = (weights.chunks_exact(4), sums.chunks_exact(4 * k));
    for (w, s) in w4.remainder().iter().zip(s4.remainder().chunks_exact(k)) {
        for f in 0..k {
            out[f] += w * s[f];
        }
    }
    for (w, s) in w4.zip(s4) {
        let (a, s) = s.split_at(k);
        let (b, s) = s.split_at(k);
        let (c, d) = s.split_at(k);
        for f in 0..k {
            out[f] += w[0] * a[f] + w[1] * b[f] + w[2] * c[f] + w[3] * d[f];
        }
    }
}

impl FieldRow {
    fn new(n_fields: usize) -> Self {
        Self {
            idx: Vec::new(),
            fields: Vec::new(),
            counts: Vec::new(),
            slots: Vec::new(),
            weights: Vec::new(),
            position: vec![0; n_fields],
        }
    }

    /// The most values that `score` keeps for a row of `z` nonzeros.
    fn kept(z: usize, n_fields: usize, k: usize) -> usize {
        z.min(n_fields) * (2 * k + 1)
    }

    /// Group the row with the nonzeros `self.idx`.
    #[inline(always)]
    fn group(&mut self, field_ids: &[i64]) {
        self.fields.clear();
        self.counts.clear();
        self.slots.clear();
        // Columns are usually laid out field by field.
        for &i in &self.idx {
            let field = field_ids[i] as usize;
            match self.fields.last() {
                Some(&last) if field < last => return self.group_unordered(field_ids),
                Some(&last) if field == last => *self.counts.last_mut().unwrap() += 1,
                _ => {
                    self.fields.push(field);
                    self.counts.push(1);
                }
            }
            self.slots.push(self.fields.len() - 1);
        }
    }

    fn group_unordered(&mut self, field_ids: &[i64]) {
        self.fields.clear();
        self.fields.extend(self.idx.iter().map(|&i| field_ids[i] as usize));
        self.fields.sort_unstable();
        self.fields.dedup();
        for (a, &field) in self.fields.iter().enumerate() {
            self.position[field] = a;
        }
        self.counts.clear();
        self.counts.resize(self.fields.len(), 0);
        self.slots.clear();
        for &i in &self.idx {
            let a = self.position[field_ids[i] as usize];
            self.counts[a] += 1;
            self.slots.push(a);
        }
    }

    #[inline(always)]
    fn load(&mut self, indices: &[i64], field_ids: &[i64]) {
        self.idx.clear();
        self.idx.extend(indices.iter().map(|&i| i as usize));
        self.group(field_ids);
    }

    /// The score of the row. With `GRAD` unset, `kept` is only scratch.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn score<const GRAD: bool>(
        &mut self,
        values: &[f64],
        w0: f64,
        w: &[f64],
        v: &[f64],
        r: &[f64],
        k: usize,
        kept: &mut [f64],
    ) -> f64 {
        let (m, n_fields) = (self.fields.len(), self.position.len());
        let (sums, kept) = kept.split_at_mut(m * k);
        let (others, kept) = kept.split_at_mut(m * k);
        let inside = &mut kept[..m];
        sums.fill(0.0);
        inside.fill(0.0);
        let mut s = w0;
        for ((&i, &x), &a) in self.idx.iter().zip(values).zip(&self.slots) {
            s += w[i] * x;
            let mut sq = [0.0; 4];
            add_factors(&mut sums[a * k..][..k], &v[i * k..][..k], x, &mut sq);
            inside[a] -= sq.iter().sum::<f64>();
        }
        let mut pairs = 0.0;
        self.weights.clear();
        self.weights.resize(m, 0.0);
        for (a, &field) in self.fields.iter().enumerate() {
            let row = &r[field * n_fields..][..n_fields];
            let sum = &sums[a * k..][..k];
            if GRAD {
                // Every pair counts twice here, once for each of its fields.
                let (before, after) = self.weights.split_at_mut(a);
                for (weight, &other) in before.iter_mut().zip(&self.fields) {
                    *weight = r[other * n_fields + field];
                }
                after[0] = 0.0;
                for (weight, &other) in after[1..].iter_mut().zip(&self.fields[a + 1..]) {
                    *weight = row[other];
                }
                let others = &mut others[a * k..][..k];
                weighted_sum(others, &self.weights, sums);
                pairs += 0.5 * dot(sum, others);
            } else {
                for (b, &other) in self.fields.iter().enumerate().skip(a + 1) {
                    pairs += row[other] * dot(sum, &sums[b * k..][..k]);
                }
            }
            if self.counts[a] > 1 {
                inside[a] = 0.5 * (dot(sum, sum) + inside[a]);
                s += row[field] * inside[a];
            }
        }
        s + pairs
    }

    /// Add `c * (d score / d v_i) / x` to `out`, for the nonzero `i` with value `x` in
    /// the field at position `a`, reading what `score` kept.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn add_factor_grad(
        &self,
        out: &mut [f64],
        c: f64,
        a: usize,
        x: f64,
        vi: &[f64],
        r: &[f64],
        kept: &[f64],
    ) {
        let (m, k) = (self.fields.len(), out.len());
        let others = &kept[(m + a) * k..][..k];
        for f in 0..k {
            out[f] += c * others[f];
        }
        if self.counts[a] > 1 {
            let sum = &kept[a * k..][..k];
            let c = c * r[self.fields[a] * (self.position.len() + 1)];
            for f in 0..k {
                out[f] += c * (sum[f] - x * vi[f]);
            }
        }
    }
}

kernel! {
    fn score_rows<K>[k](
        rows: &Rows<'_>, start: usize, out: &mut [f64], field_ids: &[i64], w0: f64, w: &[f64],
        v: &[f64], r: &[f64], n_fields: usize, k: usize,
    ) {
        let k = block_len::<K>(k);
        let (mut row, mut val, mut kept) = (FieldRow::new(n_fields), Vec::new(), Vec::new());
        for (p, out) in out.iter_mut().enumerate() {
            let values = rows.read(start + p, &mut row.idx, &mut val);
            row.group(field_ids);
            kept.resize(FieldRow::kept(values.len(), n_fields, k), 0.0);
            *out = row.score::<false>(values, w0, w, v, r, k, &mut kept);
        }
    }
}

/// The work for a row of `z` nonzeros.
fn row_cost(z: usize, n_fields: usize, k: usize) -> usize {
    (z + z.min(n_fields).pow(2)) * k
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
    rows.predict(n_rows, n_jobs, |z| row_cost(z, n_fields, k), |start, out| {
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
    /// features, from the frozen factors `v` of all features, the pair weights `r` and
    /// what `row.score` kept.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn add_row(
        &mut self,
        row: &FieldRow,
        values: &[f64],
        g: f64,
        v: &[f64],
        r: &[f64],
        k: usize,
        kept: &[f64],
    ) {
        if self.first {
            self.g_w0 += g;
            let (m, n_fields) = (row.fields.len(), row.position.len());
            for (a, &field) in row.fields.iter().enumerate() {
                let sum = &kept[a * k..][..k];
                if row.counts[a] > 1 {
                    self.add_pair(field * (n_fields + 1), g * kept[2 * m * k + a]);
                }
                for (b, &other) in row.fields.iter().enumerate().skip(a + 1) {
                    self.add_pair(field * n_fields + other, g * dot(sum, &kept[b * k..][..k]));
                }
            }
        }
        for ((&i, &x), &a) in row.idx.iter().zip(values).zip(&row.slots) {
            if !self.features.contains(&i) {
                continue;
            }
            let at = i - self.features.start;
            if !self.seen[at] {
                self.seen[at] = true;
                self.touched.push(at);
            }
            self.gw[at] += g * x;
            let gv = &mut self.gv[at * k..][..k];
            row.add_factor_grad(gv, g * x, a, x, &v[i * k..][..k], r, kept);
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
    /// no column twice: the same result as a one-row batch.
    fn fit_rows<K>[k](
        csr: &CsrView<'_>, row_orders: &[i64], loss: &RowLoss<'_>, field_ids: &[i64],
        models: &mut [ParamsMut<'_>], n_fields: usize, k: usize, h: &Hyper,
    ) {
        let k = block_len::<K>(k);
        let kept_len = FieldRow::kept(csr.max_nnz(), n_fields, k);
        let (mut s, mut kept) = (vec![0.0; models.len()], vec![0.0; kept_len * models.len()]);
        let (mut grad, mut grad_r) = (vec![0.0; k], Vec::new());
        let mut row = FieldRow::new(n_fields);
        for &at in row_orders {
            let (indices, values) = csr.row(at as usize);
            row.load(indices, field_ids);
            for (c, p) in models.iter().enumerate() {
                let kept = &mut kept[c * kept_len..][..kept_len];
                s[c] = row.score::<true>(values, p.w0[0], p.w, p.v, p.r, k, kept);
            }
            loss.grad(at as usize, &mut s);
            let m = row.fields.len();
            let gapless = m > 0 && row.fields[m - 1] - row.fields[0] == m - 1;
            for (c, p) in models.iter_mut().enumerate() {
                let (g, kept) = (s[c], &kept[c * kept_len..][..kept_len]);
                p.step_w0(g, 1.0, h);
                for ((&i, &x), &a) in row.idx.iter().zip(values).zip(&row.slots) {
                    p.step_w(i, g * x, h);
                    grad.fill(0.0);
                    row.add_factor_grad(&mut grad, g * x, a, x, &p.v[i * k..][..k], p.r, kept);
                    p.step_v(i * k, &grad, h);
                }
                for (a, &field) in row.fields.iter().enumerate() {
                    let sum = &kept[a * k..][..k];
                    if row.counts[a] > 1 {
                        p.step_r(field * (n_fields + 1), &[g * kept[2 * m * k + a]], h);
                    }
                    grad_r.clear();
                    grad_r.extend((a + 1..m).map(|b| g * dot(sum, &kept[b * k..][..k])));
                    if gapless {
                        p.step_r(field * (n_fields + 1) + 1, &grad_r, h);
                    } else {
                        for (&other, g) in row.fields[a + 1..].iter().zip(&grad_r) {
                            p.step_r(field * n_fields + other, &[*g], h);
                        }
                    }
                }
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
        return fit_rows(csr, row_orders, &loss, field_ids, models, n_fields, k, &h);
    }
    let fwfm = FwFm { field_ids, n_fields, k, z_max: csr.max_nnz() };
    let row_cost = row_cost(csr.mean_nnz(), n_fields, k);
    fit_batches(&fwfm, csr, &loss, models, &h, row_cost, n_rows, batch_size, n_jobs, row_orders);
}

/// The FwFM in the mini-batch loop. `kept` is that of `FieldRow`.
struct FwFm<'a> {
    field_ids: &'a [i64],
    n_fields: usize,
    k: usize,
    z_max: usize,
}

kernel! {
    fn score_block<K>[k](
        csr: &CsrView<'_>, rows: &[i64], loss: &RowLoss<'_>, field_ids: &[i64], n_fields: usize,
        models: &[ParamsMut<'_>], g: &mut [f64], kept: &mut [f64], kept_len: usize, k: usize,
    ) {
        let (k, n_classes) = (block_len::<K>(k), models.len());
        let mut row = FieldRow::new(n_fields);
        for (b, &at) in rows.iter().enumerate() {
            let (indices, values) = csr.row(at as usize);
            row.load(indices, field_ids);
            let g = &mut g[b * n_classes..][..n_classes];
            for (c, p) in models.iter().enumerate() {
                let kept = &mut kept[(b * n_classes + c) * kept_len..][..kept_len];
                g[c] = row.score::<true>(values, p.w0[0], p.w, p.v, p.r, k, kept);
            }
            loss.grad(at as usize, g);
        }
    }
}

kernel! {
    fn add_block<K>[k](
        csr: &CsrView<'_>, rows: &[i64], c: usize, n_classes: usize, field_ids: &[i64],
        n_fields: usize, v: &[f64], r: &[f64], g: &[f64], kept: &[f64], kept_len: usize,
        acc: &mut FwfmGradAccum, k: usize,
    ) {
        let k = block_len::<K>(k);
        let mut row = FieldRow::new(n_fields);
        for (b, &at) in rows.iter().enumerate() {
            let (indices, values) = csr.row(at as usize);
            row.load(indices, field_ids);
            let at = b * n_classes + c;
            acc.add_row(&row, values, g[at], v, r, k, &kept[at * kept_len..][..kept_len]);
        }
    }
}

impl Family for FwFm<'_> {
    type Acc = FwfmGradAccum;

    fn acc(&self, features: Range<usize>, first: bool) -> FwfmGradAccum {
        FwfmGradAccum::for_range(features, first, self.n_fields, self.k)
    }

    fn kept(&self) -> usize {
        FieldRow::kept(self.z_max, self.n_fields, self.k)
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
        return fit_rows(csr, row_orders, &loss, field_ids, &mut models, n_fields, k, &h);
    }
    let fwfm = FwFm { field_ids, n_fields, k, z_max: csr.max_nnz() };
    let row_cost = row_cost(csr.mean_nnz(), n_fields, k);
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

    #[allow(clippy::too_many_arguments)]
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
