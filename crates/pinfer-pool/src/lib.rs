//! Persistent, optionally pinned worker threads with a spin-then-futex
//! barrier (PLAN.md §3.5, milestone M5).
//!
//! * [`Pool::broadcast`] runs `f(0) .. f(active - 1)`, one index per thread,
//!   and returns when all of them have finished. The calling thread is worker
//!   0, so a pool of `n` threads spawns `n - 1`. Only the `active - 1` workers
//!   it needs are woken and waited for (M7: a pool sized for prefill also
//!   serves decode on fewer threads).
//! * A waiting thread spins for [`spin limit`](Pool::spin_limit) and then
//!   parks. Rust std's parker is a futex on Linux, so an idle pool costs no
//!   CPU and a pool with more threads than CPUs does not collapse into
//!   spinning (the limit is zero then).
//! * With pinning, the threads take the **last** `n` CPUs of the set the
//!   process may run on, worker `i` the `i`-th counted from the end (on the
//!   4-core Pi 5: T=1 → {3}, T=2 → {3,2}, T=3 → {3,2,1}; CPU0, which takes the
//!   interrupts, is used last). So `active` threads of a larger pool run on
//!   the same CPUs as a pool of `active` threads (M7; until M6 worker `i` took
//!   the `i`-th of the last `n` counted upwards, the same sets).
//!
//! The pool knows nothing about the work: callers split it by the worker
//! index. [`Pool::par_chunks_mut`] does the common case, a static contiguous
//! partition of an output slice.

mod affinity;

pub use affinity::{Mempolicy, set_mempolicy};

use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

/// How long a waiting thread spins before it parks. Long enough to cover the
/// serial work between two matrix products of a forward pass.
pub const DEFAULT_SPIN: Duration = Duration::from_micros(1000);

/// One published job: a type-erased `&F` and the function that calls it.
#[derive(Clone)]
struct Job {
    data: *const (),
    call: unsafe fn(*const (), usize),
    caller: Thread,
}

/// `signal` packs the generation (high half) and the active thread count of
/// its job (low half), so that a worker reads both with one load.
fn signal(generation: u32, active: usize) -> u64 {
    (u64::from(generation) << 32) | active as u64
}

fn generation_of(signal: u64) -> u32 {
    (signal >> 32) as u32
}

fn active_of(signal: u64) -> usize {
    (signal & 0xffff_ffff) as usize
}

struct Shared {
    /// Generation and active count: the generation is bumped once per job,
    /// and once at shutdown.
    signal: AtomicU64,
    /// Active workers that have not yet finished the current job.
    remaining: AtomicUsize,
    /// Written only by the dispatching thread while `remaining == 0`, read by
    /// each active worker once after it has seen the new generation (workers
    /// past the job's active count never read it).
    job: UnsafeCell<Option<Job>>,
    shutdown: AtomicBool,
    panicked: AtomicBool,
    spin: Duration,
}

// SAFETY: `job` is the only non-Sync field. It is written by one dispatcher
// (serialised by `Pool::dispatch`) while no worker reads it (`remaining == 0`
// means every active worker has finished reading the previous job, and the
// others do not read it), and the Release store of `signal` / Acquire load in
// the workers orders the write before the reads. The pointer inside is only dereferenced while the dispatcher
// waits, so the closure it points to is alive; the closure is `Sync`.
unsafe impl Sync for Shared {}
// SAFETY: as above; the raw pointer in `job` has no thread affinity.
unsafe impl Send for Shared {}

/// Spin until `ready()`, parking once the spin limit has passed.
fn wait_until(spin: Duration, ready: impl Fn() -> bool) {
    if ready() {
        return;
    }
    if !spin.is_zero() {
        let start = Instant::now();
        loop {
            for _ in 0..64 {
                if ready() {
                    return;
                }
                std::hint::spin_loop();
            }
            if start.elapsed() >= spin {
                break;
            }
        }
    }
    // `unpark` before `park` leaves a token, so a wake-up cannot be lost; the
    // loop absorbs spurious and stale ones.
    while !ready() {
        thread::park();
    }
}

fn worker(shared: &Shared, index: usize, cpu: Option<usize>) {
    if let Some(c) = cpu {
        affinity::pin_current(&[c]);
    }
    let mut seen = 0u32;
    loop {
        wait_until(shared.spin, || {
            generation_of(shared.signal.load(Ordering::Acquire)) != seen
        });
        // One load for both halves: a worker that is not part of this job may
        // already see the next one, and must then act on that one's count.
        let sig = shared.signal.load(Ordering::Acquire);
        seen = generation_of(sig);
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        if index >= active_of(sig) {
            continue;
        }
        // SAFETY: the dispatcher wrote the job before the signal store this
        // thread has just acquired, and does not write it again until this
        // thread (one of the job's active workers) has decremented
        // `remaining`.
        let job = unsafe { (*shared.job.get()).clone() }.expect("a job was published");
        // SAFETY: the dispatcher waits for `remaining == 0` before it
        // returns, so `data` still points to the live closure that `call` was
        // instantiated for.
        let r = catch_unwind(AssertUnwindSafe(|| unsafe { (job.call)(job.data, index) }));
        if r.is_err() {
            shared.panicked.store(true, Ordering::Release);
        }
        if shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            job.caller.unpark();
        }
    }
}

/// Call the closure behind `data` with `index`.
///
/// # Safety
/// `data` must point to a live `F`.
unsafe fn call<F: Fn(usize) + Sync>(data: *const (), index: usize) {
    // SAFETY: the caller guarantees `data` points to a live `F`.
    let f = unsafe { &*data.cast::<F>() };
    f(index);
}

/// Blocks until the current job has finished, also when the dispatcher's own
/// share panics: the workers must not outlive the closure they borrow.
struct Finish<'a>(&'a Shared);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        let s = self.0;
        wait_until(s.spin, || s.remaining.load(Ordering::Acquire) == 0);
    }
}

/// A fixed set of worker threads.
pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Held while a job is in flight.
    dispatch: Mutex<()>,
    /// The CPU of each worker, if pinned.
    cpus: Option<Vec<usize>>,
    /// The creating thread's affinity before pinning, restored on drop.
    restore: Option<(thread::ThreadId, Vec<usize>)>,
}

impl Pool {
    /// A pool of `threads` (at least 1) with [`DEFAULT_SPIN`], overridable by
    /// `PINFER_SPIN_US`. With `pin`, each thread (the calling thread
    /// included) is bound to one CPU; pinning is skipped where it cannot work
    /// (not Linux, or more threads than allowed CPUs).
    pub fn new(threads: usize, pin: bool) -> Pool {
        let spin = std::env::var("PINFER_SPIN_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(DEFAULT_SPIN, Duration::from_micros);
        Pool::with_spin(threads, pin, spin)
    }

    /// [`Pool::new`] with an explicit spin limit.
    pub fn with_spin(threads: usize, pin: bool, spin: Duration) -> Pool {
        let threads = threads.max(1);
        let allowed = affinity::allowed_cpus();
        let n_cpus = allowed.as_ref().map_or_else(
            || thread::available_parallelism().map_or(1, |n| n.get()),
            Vec::len,
        );
        let cpus = match &allowed {
            Some(a) if pin && threads <= a.len() => {
                Some(a.iter().rev().take(threads).copied().collect::<Vec<_>>())
            }
            _ => None,
        };
        let shared = Arc::new(Shared {
            signal: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            shutdown: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            // Spinning on an oversubscribed machine steals the CPU from the
            // thread that is being waited for.
            spin: if threads > n_cpus {
                Duration::ZERO
            } else {
                spin
            },
        });
        let restore = match (&cpus, allowed) {
            (Some(c), Some(a)) if affinity::pin_current(&c[..1]) => {
                Some((thread::current().id(), a))
            }
            _ => None,
        };
        let workers = (1..threads)
            .map(|i| {
                let s = Arc::clone(&shared);
                let cpu = cpus.as_ref().map(|c| c[i]);
                thread::Builder::new()
                    .name(format!("pinfer-{i}"))
                    .spawn(move || worker(&s, i, cpu))
                    .expect("spawn a pool worker")
            })
            .collect();
        Pool {
            shared,
            workers,
            dispatch: Mutex::new(()),
            cpus,
            restore,
        }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// The CPU each thread is bound to (index = worker), or `None`.
    pub fn cpus(&self) -> Option<&[usize]> {
        self.cpus.as_deref()
    }

    pub fn spin_limit(&self) -> Duration {
        self.shared.spin
    }

    /// Run `f(i)` for every `i` in `0 .. active.min(threads)`, each on its own
    /// thread (`f(0)` on the caller), and wait for all of them.
    ///
    /// If the pool is already busy (another thread is dispatching, or `f`
    /// itself called back in), the indices run one after the other on the
    /// caller instead, so `f` must not rely on them running concurrently.
    ///
    /// # Panics
    /// If `f` panics on any thread.
    pub fn broadcast<F: Fn(usize) + Sync>(&self, active: usize, f: F) {
        let active = active.clamp(1, self.threads());
        if active == 1 {
            f(0);
            return;
        }
        let _guard = match self.dispatch.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => {
                (0..active).for_each(f);
                return;
            }
        };
        let s = &*self.shared;
        let job = Job {
            data: (&raw const f).cast(),
            call: call::<F>,
            caller: thread::current(),
        };
        // SAFETY: the dispatch lock makes this the only writer, and the
        // previous job has finished (`Finish` waited for `remaining == 0`),
        // so no worker is reading.
        unsafe { *s.job.get() = Some(job) };
        s.remaining.store(active - 1, Ordering::Relaxed);
        // Only the dispatcher (holding the lock) and `drop` store `signal`.
        let next = generation_of(s.signal.load(Ordering::Relaxed)).wrapping_add(1);
        s.signal.store(signal(next, active), Ordering::Release);
        for w in &self.workers[..active - 1] {
            w.thread().unpark();
        }
        let finish = Finish(s);
        f(0);
        drop(finish);
        if s.panicked.swap(false, Ordering::AcqRel) {
            panic!("a pool worker panicked");
        }
    }

    /// Apply `f(first_chunk_index, chunks)` to contiguous groups of
    /// `chunk`-sized pieces of `data`, one group per thread, on up to
    /// `active` threads. The partition depends only on the lengths and the
    /// thread count; the last chunk may be shorter than `chunk`.
    pub fn par_chunks_mut<T, F>(&self, data: &mut [T], chunk: usize, active: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        assert!(chunk > 0, "par_chunks_mut: chunk must be positive");
        let len = data.len();
        let n_chunks = len.div_ceil(chunk);
        let active = active.min(self.threads()).min(n_chunks).max(1);
        if active == 1 {
            f(0, data);
            return;
        }
        let per = n_chunks.div_ceil(active);
        let parts = SendPtr(data.as_mut_ptr());
        self.broadcast(active, |i| {
            let first = i * per;
            if first >= n_chunks {
                return;
            }
            let start = first * chunk;
            let end = len.min((first + per) * chunk);
            // SAFETY: `start..end` lies inside `data`, the ranges of the
            // indices are disjoint, and `data` stays mutably borrowed until
            // `broadcast` has returned.
            let part =
                unsafe { std::slice::from_raw_parts_mut(parts.get().add(start), end - start) };
            f(first, part);
        });
    }
}

impl Pool {
    /// [`Pool::par_chunks_mut`] over two slices at once: `a` in chunks of
    /// `chunk_a`, `b` in chunks of `chunk_b`, both with the same number of
    /// chunks; `f(first_chunk, a_part, b_part)` gets the same range of
    /// chunks of each.
    ///
    /// # Panics
    /// If a chunk size is zero or the two slices do not have the same
    /// number of chunks.
    pub fn par_zip_chunks_mut<A, B, F>(
        &self,
        a: &mut [A],
        chunk_a: usize,
        b: &mut [B],
        chunk_b: usize,
        active: usize,
        f: F,
    ) where
        A: Send,
        B: Send,
        F: Fn(usize, &mut [A], &mut [B]) + Sync,
    {
        assert!(chunk_a > 0 && chunk_b > 0, "par_zip_chunks_mut: zero chunk");
        let n_chunks = a.len().div_ceil(chunk_a);
        assert_eq!(
            n_chunks,
            b.len().div_ceil(chunk_b),
            "par_zip_chunks_mut: different chunk counts"
        );
        let (la, lb) = (a.len(), b.len());
        let active = active.min(self.threads()).min(n_chunks).max(1);
        if active == 1 {
            f(0, a, b);
            return;
        }
        let per = n_chunks.div_ceil(active);
        let (pa, pb) = (SendPtr(a.as_mut_ptr()), SendPtr(b.as_mut_ptr()));
        self.broadcast(active, |i| {
            let first = i * per;
            if first >= n_chunks {
                return;
            }
            let end = first + per;
            let (sa, ea) = (first * chunk_a, la.min(end * chunk_a));
            let (sb, eb) = (first * chunk_b, lb.min(end * chunk_b));
            // SAFETY: the ranges lie inside `a` and `b`, those of different
            // indices are disjoint, and both slices stay mutably borrowed
            // until `broadcast` has returned.
            let (part_a, part_b) = unsafe {
                (
                    std::slice::from_raw_parts_mut(pa.get().add(sa), ea - sa),
                    std::slice::from_raw_parts_mut(pb.get().add(sb), eb - sb),
                )
            };
            f(first, part_a, part_b);
        });
    }
}

/// A pointer that may be shared with the workers; see the use above.
struct SendPtr<T>(*mut T);

impl<T> SendPtr<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

// SAFETY: only used to carve disjoint sub-slices of a `&mut [T]` with
// `T: Send`, while the original borrow is held.
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        let s = &self.shared;
        let next = generation_of(s.signal.load(Ordering::Relaxed)).wrapping_add(1);
        s.signal
            .store(signal(next, self.threads()), Ordering::Release);
        for w in &self.workers {
            w.thread().unpark();
        }
        for w in self.workers.drain(..) {
            // A worker catches the panics of jobs, so this cannot fail.
            let _ = w.join();
        }
        if let Some((id, cpus)) = self.restore.take()
            && thread::current().id() == id
        {
            affinity::pin_current(&cpus);
        }
    }
}

#[cfg(test)]
mod tests;
