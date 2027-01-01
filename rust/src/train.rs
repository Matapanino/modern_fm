//! What the FM, FFM and FwFM trainers share: one model's parameters, the loss of a
//! row, and the mini-batch loop (docs/optimization_spec.md, "Parallelism").

use std::ops::Range;


use crate::data::CsrView;
use crate::optimizer::{
    loss_grad, step_block, AdamStateMut, FtrlStateMut, GroupStateMut, Hyper, Loss,
};

/// The parameters of one model (one class) with the optimizer state of each, or the
/// part of them that belongs to a range of features. `r` is FwFM's field-pair
/// matrix, empty for FM and FFM.
pub struct ParamsMut<'a> {
    pub w0: &'a mut [f64],
    pub w: &'a mut [f64],
    pub v: &'a mut [f64],
    pub r: &'a mut [f64],
    pub w0_st: GroupStateMut<'a>,
    pub w_st: GroupStateMut<'a>,
    pub v_st: GroupStateMut<'a>,
    pub r_st: GroupStateMut<'a>,
}

impl<'a> ParamsMut<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        w0: &'a mut f64,
        w: &'a mut [f64],
        v: &'a mut [f64],
        acc_w0: &'a mut f64,
        acc_w: &'a mut [f64],
        acc_v: &'a mut [f64],
        adam: &'a mut AdamStateMut<'_>,
        ftrl: &'a mut FtrlStateMut<'_>,
    ) -> Self {
        use std::slice::from_mut;
        Self {
            w0: from_mut(w0),
            w,
            v,
            r: &mut [],
            w0_st: GroupStateMut {
                acc: from_mut(acc_w0),
                m: from_mut(adam.m_w0),
                s: from_mut(adam.s_w0),
                t: from_mut(adam.t_w0),
                z: from_mut(ftrl.z_w0),
                n: from_mut(ftrl.n_w0),
            },
            w_st: GroupStateMut {
                acc: acc_w, m: adam.m_w, s: adam.s_w, t: adam.t_w, z: ftrl.z_w, n: ftrl.n_w,
            },
            v_st: GroupStateMut {
                acc: acc_v, m: adam.m_v, s: adam.s_v, t: adam.t_v, z: ftrl.z_v, n: ftrl.n_v,
            },
            r_st: GroupStateMut::default(),
        }
    }

    /// Split into one part per feature range. The first part also gets `w0` and `r`.
    fn split_features<'s>(
        &'s mut self,
        ranges: &'s [Range<usize>],
    ) -> impl Iterator<Item = ParamsMut<'s>> + 's {
        let v_len = self.v.len() / self.w.len().max(1); // factors per feature
        let (mut w0, mut w, mut v, mut r) =
            (&mut *self.w0, &mut *self.w, &mut *self.v, &mut *self.r);
        let mut w0_st = self.w0_st.reborrow();
        let (mut w_st, mut v_st) = (self.w_st.reborrow(), self.v_st.reborrow());
        let mut r_st = self.r_st.reborrow();
        ranges.iter().map(move |range| {
            let n = range.len();
            ParamsMut {
                w0: std::mem::take(&mut w0),
                w: split_off(&mut w, n),
                v: split_off(&mut v, n * v_len),
                r: std::mem::take(&mut r),
                w0_st: std::mem::take(&mut w0_st),
                w_st: w_st.split_off(n),
                v_st: v_st.split_off(n * v_len),
                r_st: std::mem::take(&mut r_st),
            }
        })
    }

    /// Step the bias. It is not regularized.
    #[inline(always)]
    pub fn step_w0(&mut self, g: f64, bsz: f64, h: &Hyper) {
        step_block(self.w0, 0, &[g], bsz, 0.0, 0.0, &mut self.w0_st, h.lr, h.opt);
    }

    /// Step the weight of feature `i`.
    #[inline(always)]
    pub fn step_w(&mut self, i: usize, g: f64, h: &Hyper) {
        step_block(self.w, i, &[g], 1.0, h.l1_linear, h.l2_linear, &mut self.w_st, h.lr, h.opt);
    }

    /// Step FwFM's pair weights from `base` on.
    #[inline(always)]
    pub fn step_r(&mut self, base: usize, g: &[f64], h: &Hyper) {
        step_block(self.r, base, g, 1.0, h.l1_factors, h.l2_factors, &mut self.r_st, h.lr, h.opt);
    }

    /// Step the factors from `base` on.
    #[inline(always)]
    pub fn step_v(&mut self, base: usize, g: &[f64], h: &Hyper) {
        step_block(self.v, base, g, 1.0, h.l1_factors, h.l2_factors, &mut self.v_st, h.lr, h.opt);
    }
}

/// Split the first `len` entries off `buf`. An empty buffer (the state of an
/// inactive optimizer) yields empty slices.
pub fn split_off<'a>(buf: &mut &'a mut [f64], len: usize) -> &'a mut [f64] {
    if buf.is_empty() {
        return Default::default();
    }
    let (head, tail) = std::mem::take(buf).split_at_mut(len);
    *buf = tail;
    head
}

/// Floating-point sums run over this many independent lanes, as one long chain of
/// additions cannot use vector instructions. It changes the last bits only.
const LANES: usize = 4;

/// `<a, b>`.
#[inline(always)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, b4) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let rest: f64 = a4.remainder().iter().zip(b4.remainder()).map(|(x, y)| x * y).sum();
    let mut sum = [0.0; LANES];
    for (x, y) in a4.zip(b4) {
        for l in 0..LANES {
            sum[l] += x[l] * y[l];
        }
    }
    (sum[0] + sum[1]) + (sum[2] + sum[3]) + rest
}

/// `cache += x * v`, adding the squares of the added values to `sq`.
#[inline(always)]
pub fn add_factors(cache: &mut [f64], v: &[f64], x: f64, sq: &mut [f64; LANES]) {
    let (mut cache, v) = (cache.chunks_exact_mut(LANES), v.chunks_exact(LANES));
    let rest = v.remainder();
    for (c, v) in cache.by_ref().zip(v) {
        for l in 0..LANES {
            let vx = v[l] * x;
            c[l] += vx;
            sq[l] += vx * vx;
        }
    }
    for (l, (c, v)) in cache.into_remainder().iter_mut().zip(rest).enumerate() {
        let vx = v * x;
        *c += vx;
        sq[l] += vx * vx;
    }
}

/// The targets, weights and loss of one fit.
pub struct RowLoss<'a> {
    pub sample_weight: &'a [f64],
    pub target: Target<'a>,
}

pub enum Target<'a> {
    /// One score per row.
    Scalar { y: &'a [f64], loss: Loss },
    /// One logit per class, class indices in `y`, label smoothing.
    Softmax { y: &'a [i64], smoothing: f64 },
}

impl RowLoss<'_> {
    /// Replace the scores `s` of row `r` (one per class) with the loss gradients.
    #[inline(always)]
    pub fn grad(&self, r: usize, s: &mut [f64]) {
        let sw = self.sample_weight[r];
        match self.target {
            Target::Scalar { y, loss } => s[0] = sw * loss_grad(loss, s[0], y[r]),
            Target::Softmax { y, smoothing } => {
                // Stable softmax: subtract the maximum, sum the exponentials in class order.
                let n = s.len();
                let off = if n > 1 { smoothing / (n as f64 - 1.0) } else { 0.0 };
                let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0;
                for p in s.iter_mut() {
                    *p = (*p - max).exp();
                    sum += *p;
                }
                let yc = y[r] as usize;
                for (c, p) in s.iter_mut().enumerate() {
                    let target = if c == yc { 1.0 - smoothing } else { off };
                    *p = sw * (*p / sum - target);
                }
            }
        }
    }
}

/// How many threads to split `work` (nonzeros times factors, roughly) across: each
/// has to get `min_work`, as waking a thread up costs more than a small batch.
///
/// The pool's threads do not survive a fork, and waiting for them would hang, so a
/// forked child of the process that used the pool first runs serially.
pub fn threads_for(n_jobs: usize, work: usize, min_work: usize) -> usize {
    static POOL_OWNER: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let threads = n_jobs.min(work / min_work).max(1);
    let pid = std::process::id();
    if threads > 1 && *POOL_OWNER.get_or_init(|| pid) != pid {
        return 1;
    }
    threads
}

/// The least work per thread that makes splitting a training batch worthwhile
/// (measured: two threads break even at about 0.2 ms of serial work).
const MIN_TRAIN_WORK: usize = 1 << 17;

/// Chunks of rows per thread, more than one because cores differ in speed.
pub const CHUNKS_PER_THREAD: usize = 4;

/// Run `f` on every item, at most `threads` of them at a time. A thread that is done
/// with one takes the next.
pub fn share<T: Send>(
    threads: usize,
    items: impl Iterator<Item = T> + Send,
    f: impl Fn(T) + Sync,
) {
    let items = std::sync::Mutex::new(items);
    let work = || loop {
        let item = items.lock().unwrap().next();
        match item {
            Some(item) => f(item),
            None => break,
        }
    };
    rayon::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|_| work());
        }
        work();
    });
}

/// Rows per thread that are scored before their gradients are added up; bounds the
/// per-row buffers for large batches.
const BLOCK: usize = 1024;

/// The most values that `Family::score` keeps at a time (32 MB).
const MAX_KEPT: usize = 1 << 22;

/// A model family in the mini-batch loop. Rows come in blocks: `score` runs on parts
/// of a block, `add` on the whole block for one class and range of features.
pub trait Family: Sync {
    /// The gradient sums of one class over a range of features.
    type Acc: Send;

    /// `first` marks the range that also holds the bias (and FwFM's `r`).
    fn acc(&self, features: Range<usize>, first: bool) -> Self::Acc;

    /// How many values per row and class `score` keeps for `add`.
    fn kept(&self) -> usize;

    /// For each row and class, write the loss gradient to `g` and fill `kept`.
    fn score(
        &self, csr: &CsrView, rows: &[i64], loss: &RowLoss<'_>, models: &[ParamsMut<'_>],
        g: &mut [f64], kept: &mut [f64],
    );

    /// Add the gradients of class `c` of `n_classes`, from the frozen `model`.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self, csr: &CsrView, rows: &[i64], c: usize, n_classes: usize, model: &ParamsMut<'_>,
        g: &[f64], kept: &[f64], acc: &mut Self::Acc,
    );

    /// Update the parameters of the range with the batch means and clear `acc`.
    fn apply(&self, acc: &mut Self::Acc, p: &mut ParamsMut<'_>, bsz: f64, h: &Hyper);
}

/// Mini-batch training of one model per class. Threads share the rows while scoring
/// and split the features (and classes) for the rest. So each gradient is summed by
/// one thread, in row order, and the result does not depend on `n_jobs`.
/// `row_cost` is the work for one row and class.
#[allow(clippy::too_many_arguments)]
pub fn fit_batches<F: Family>(
    family: &F,
    csr: &CsrView,
    loss: &RowLoss<'_>,
    models: &mut [ParamsMut<'_>],
    h: &Hyper,
    row_cost: usize,
    n_rows: usize,
    batch_size: usize,
    n_jobs: usize,
    row_orders: &[i64],
) {
    let (n_classes, n_features) = (models.len(), models[0].w.len());
    let batch_size = batch_size.min(n_rows).max(1);
    let threads = threads_for(n_jobs, batch_size * n_classes * row_cost, MIN_TRAIN_WORK);
    let ranges = feature_ranges(csr, n_features, threads.div_ceil(n_classes));
    let mut parts: Vec<(usize, F::Acc)> = (0..n_classes)
        .flat_map(|c| ranges.iter().enumerate().map(move |(i, r)| (c, i, r.clone())))
        .map(|(c, i, range)| (c, family.acc(range, i == 0)))
        .collect();
    let group = parts.len().div_ceil(threads);

    let kept_len = n_classes * family.kept();
    let block = (BLOCK * threads).min(MAX_KEPT / kept_len.max(1)).clamp(1, batch_size);
    let (mut g, mut kept) = (vec![0.0; block * n_classes], vec![0.0; block * kept_len]);
    for batch in row_orders.chunks(n_rows).flat_map(|epoch| epoch.chunks(batch_size)) {
        for rows in batch.chunks(block) {
            let (g, kept) = (&mut g[..rows.len() * n_classes], &mut kept[..rows.len() * kept_len]);
            let models = &*models;
            if threads == 1 {
                family.score(csr, rows, loss, models, g, kept);
                for (c, acc) in &mut parts {
                    family.add(csr, rows, *c, n_classes, &models[*c], g, kept, acc);
                }
                continue;
            }
            let chunk = rows.len().div_ceil(CHUNKS_PER_THREAD * threads);
            let mut rest = &mut *kept;
            let kept_chunks = std::iter::repeat_with(move || {
                let len = (chunk * kept_len).min(rest.len());
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(len);
                rest = tail;
                head
            });
            let chunks = rows.chunks(chunk).zip(g.chunks_mut(chunk * n_classes)).zip(kept_chunks);
            share(threads, chunks, |((rows, g), kept)| {
                family.score(csr, rows, loss, models, g, kept);
            });
            let (g, kept) = (&*g, &*kept);
            share(threads, parts.chunks_mut(group), |parts| {
                for (c, acc) in parts {
                    family.add(csr, rows, *c, n_classes, &models[*c], g, kept, acc);
                }
            });
        }
        let bsz = batch.len() as f64;
        let params = models.iter_mut().flat_map(|m| m.split_features(&ranges));
        let mut steps: Vec<_> = parts.iter_mut().zip(params).collect();
        let apply = |((_, acc), p): &mut (&mut (usize, F::Acc), ParamsMut<'_>)| {
            family.apply(acc, p, bsz, h);
        };
        if threads == 1 {
            steps.iter_mut().for_each(apply);
        } else {
            share(threads, steps.chunks_mut(group), |steps| steps.iter_mut().for_each(apply));
        }
    }
}

/// Cut the features into at most `n_parts` ranges with about equally many nonzeros.
fn feature_ranges(csr: &CsrView, n_features: usize, n_parts: usize) -> Vec<Range<usize>> {
    if n_parts == 1 {
        return std::iter::once(0..n_features).collect();
    }
    let mut counts = vec![0usize; n_features];
    for &i in csr.indices {
        counts[i as usize] += 1;
    }
    let (mut ranges, mut start, mut seen) = (Vec::with_capacity(n_parts), 0, 0);
    for (i, count) in counts.iter().enumerate() {
        seen += count;
        if seen * n_parts >= csr.indices.len() * (ranges.len() + 1) && ranges.len() + 1 < n_parts {
            ranges.push(start..i + 1);
            start = i + 1;
        }
    }
    ranges.push(start..n_features);
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn share_runs_every_item_on_at_most_the_given_threads() {
        for threads in [1, 2, 3] {
            let (now, most, sum) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
            share(threads, 0..40, |i| {
                most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(1));
                sum.fetch_add(i, Ordering::SeqCst);
                now.fetch_sub(1, Ordering::SeqCst);
            });
            assert!(most.into_inner() <= threads);
            assert_eq!(sum.into_inner(), 780);
        }
    }
}
