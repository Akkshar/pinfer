use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::Pool;

/// Spinning, parking immediately, and more threads than this machine has
/// CPUs all have to give the same answers.
fn pools() -> Vec<Pool> {
    vec![
        Pool::with_spin(1, false, Duration::from_micros(50)),
        Pool::with_spin(2, false, Duration::from_micros(50)),
        Pool::with_spin(4, true, Duration::from_millis(1)),
        Pool::with_spin(3, false, Duration::ZERO),
        Pool::with_spin(67, true, Duration::from_millis(1)),
    ]
}

#[test]
fn broadcast_runs_every_index_once() {
    for pool in pools() {
        for active in [0, 1, 2, 3, 4, 100] {
            let hits: Vec<AtomicUsize> = (0..pool.threads()).map(|_| AtomicUsize::new(0)).collect();
            pool.broadcast(active, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            let want = active.clamp(1, pool.threads());
            for (i, h) in hits.iter().enumerate() {
                assert_eq!(h.load(Ordering::Relaxed), usize::from(i < want), "{i}");
            }
        }
    }
}

/// Many short jobs in a row, with pauses that let the workers park.
#[test]
fn repeated_jobs_do_not_lose_wakeups() {
    for pool in pools() {
        let rounds = if pool.threads() > 8 { 50 } else { 2000 };
        let total = AtomicUsize::new(0);
        for r in 0..rounds {
            pool.broadcast(pool.threads(), |i| {
                total.fetch_add(i + 1, Ordering::Relaxed);
            });
            if r % 500 == 499 {
                std::thread::sleep(Duration::from_millis(3));
            }
        }
        let n = pool.threads();
        assert_eq!(total.load(Ordering::Relaxed), rounds * n * (n + 1) / 2);
    }
}

/// Jobs on different numbers of threads in a row (a prefill-sized pool
/// serving decode on fewer): the workers past a job's count are neither run
/// nor waited for, and none of them runs a job twice or misses one.
#[test]
fn mixed_active_counts_run_each_index_once() {
    for pool in pools() {
        let n = pool.threads();
        let rounds = if n > 8 { 60 } else { 3000 };
        let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        let mut want = vec![0usize; n];
        for r in 0..rounds {
            let active = [n, 1, 2, n.saturating_sub(1), 3][r % 5].clamp(1, n);
            pool.broadcast(active, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            for w in want.iter_mut().take(active) {
                *w += 1;
            }
            if r % 700 == 699 {
                std::thread::sleep(Duration::from_millis(3));
            }
        }
        for (i, (h, w)) in hits.iter().zip(&want).enumerate() {
            assert_eq!(h.load(Ordering::Relaxed), *w, "worker {i} of {n}");
        }
    }
}

#[test]
fn par_chunks_mut_covers_every_element_once() {
    for pool in pools() {
        for (len, chunk) in [(0, 1), (1, 1), (55, 5), (57, 5), (1000, 7), (3, 8)] {
            for active in [1, 2, 4, 100] {
                let mut data = vec![0u32; len];
                pool.par_chunks_mut(&mut data, chunk, active, |first, part| {
                    for (j, v) in part.iter_mut().enumerate() {
                        *v += (first * chunk + j) as u32 + 1;
                    }
                });
                for (i, &v) in data.iter().enumerate() {
                    assert_eq!(v, i as u32 + 1, "len {len} chunk {chunk} active {active}");
                }
            }
        }
    }
}

#[test]
fn par_zip_chunks_mut_pairs_the_same_chunks() {
    for pool in pools() {
        for (n, ca, cb) in [(1, 4, 1), (10, 32, 1), (192, 32, 1), (7, 3, 2)] {
            for active in [1, 2, 4, 100] {
                // `n` chunks of `ca` (the last one short) and of `cb`.
                let mut a = vec![0u32; n * ca - ca / 2];
                let mut b = vec![0u32; n * cb];
                pool.par_zip_chunks_mut(&mut a, ca, &mut b, cb, active, |first, pa, pb| {
                    for (j, v) in pa.iter_mut().enumerate() {
                        *v += (first * ca + j) as u32 + 1;
                    }
                    for (j, v) in pb.iter_mut().enumerate() {
                        *v += (first * cb + j) as u32 + 1;
                    }
                });
                for (i, &v) in a.iter().enumerate() {
                    assert_eq!(v, i as u32 + 1, "a: n {n} active {active}");
                }
                for (i, &v) in b.iter().enumerate() {
                    assert_eq!(v, i as u32 + 1, "b: n {n} active {active}");
                }
            }
        }
    }
}

#[test]
fn nested_dispatch_runs_inline_instead_of_deadlocking() {
    let pool = Pool::with_spin(3, false, Duration::from_micros(50));
    let inner = AtomicUsize::new(0);
    pool.broadcast(3, |_| {
        pool.broadcast(3, |_| {
            inner.fetch_add(1, Ordering::Relaxed);
        });
    });
    assert_eq!(inner.load(Ordering::Relaxed), 9);
}

#[test]
fn a_panic_on_any_thread_reaches_the_caller_and_the_pool_survives() {
    let pool = Pool::with_spin(3, false, Duration::from_micros(50));
    for bad in 0..3 {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.broadcast(3, |i| assert_ne!(i, bad, "expected panic"));
        }));
        assert!(r.is_err(), "thread {bad}");
        let n = AtomicUsize::new(0);
        pool.broadcast(3, |_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 3);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn pinning_takes_the_last_cpus_and_restores_the_caller() {
    let before = crate::affinity::allowed_cpus().expect("affinity");
    let n = 2.min(before.len());
    {
        let pool = Pool::with_spin(n, true, Duration::from_micros(50));
        let want: Vec<usize> = before.iter().rev().take(n).copied().collect();
        assert_eq!(pool.cpus(), Some(&want[..]));
        let seen: Vec<std::sync::Mutex<Vec<usize>>> = (0..n).map(|_| Default::default()).collect();
        pool.broadcast(n, |i| {
            *seen[i].lock().expect("lock") = crate::affinity::allowed_cpus().expect("affinity");
        });
        for (i, s) in seen.iter().enumerate() {
            assert_eq!(*s.lock().expect("lock"), [before[before.len() - 1 - i]]);
        }
    }
    assert_eq!(crate::affinity::allowed_cpus().expect("affinity"), before);
}
