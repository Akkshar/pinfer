//! A tiny scoped fork-join helper. Work is split into contiguous groups of
//! output chunks, so every output element is computed by exactly the same
//! instructions whatever the thread count: results do not depend on it.

/// Apply `f(first_chunk_index, chunks)` to contiguous groups of `chunk`-sized
/// pieces of `data`, on up to `threads` threads. `data.len()` must be a
/// multiple of `chunk`. Runs inline when one thread is enough.
pub(crate) fn par_chunks_mut<F>(data: &mut [f32], chunk: usize, threads: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    debug_assert!(chunk > 0 && data.len().is_multiple_of(chunk));
    let n_chunks = data.len() / chunk;
    let threads = threads.min(n_chunks).max(1);
    if threads == 1 {
        f(0, data);
        return;
    }
    let per = n_chunks.div_ceil(threads);
    std::thread::scope(|s| {
        let f = &f;
        for (i, part) in data.chunks_mut(per * chunk).enumerate() {
            s.spawn(move || f(i * per, part));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::par_chunks_mut;

    #[test]
    fn covers_every_chunk_once_for_any_thread_count() {
        for threads in [1, 2, 3, 7, 64] {
            let mut data = vec![0f32; 5 * 11];
            par_chunks_mut(&mut data, 5, threads, |first, part| {
                for (j, c) in part.as_chunks_mut::<5>().0.iter_mut().enumerate() {
                    c.fill((first + j) as f32 + 1.0);
                }
            });
            for (i, c) in data.as_chunks::<5>().0.iter().enumerate() {
                assert!(c.iter().all(|&v| v == i as f32 + 1.0), "threads={threads}");
            }
        }
    }
}
