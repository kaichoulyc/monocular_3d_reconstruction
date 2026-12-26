//! Back-to-front IEEE-754 float32 log-depth counting sort and async background sorter.
//!
//! Direct port of `web/viewer.js::sortSplatsDepth`.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const SORT_BUCKETS: usize = 65_536;
const NEAR_CULL_Z: f32 = 0.01;
const SORT_DIR_DOT_THRESHOLD: f32 = 0.999_968; // cos(0.008 rad)

/// Reusable scratch buffers for zero-allocation repeated depth sorts.
#[derive(Default)]
pub struct SortScratch {
    counts: Vec<u32>,
    keys: Vec<u16>,
    vis_idx: Vec<u32>,
    vis_bits: Vec<u32>,
}

/// Sort `positions` back-to-front using IEEE-754 float32 bit mapping and near-plane culling.
///
/// Returns the number of visible splats (`d > 0.01`) written into `out`.
pub fn sort_splats_depth(
    positions: &[[f32; 3]],
    view_dir: [f32; 3],
    camera_pos: [f32; 3],
    scratch: &mut SortScratch,
    out: &mut Vec<u32>,
) -> usize {
    let count = positions.len();
    out.resize(count, 0);
    if count == 0 {
        return 0;
    }

    if scratch.counts.len() != SORT_BUCKETS {
        scratch.counts.resize(SORT_BUCKETS, 0);
    }
    if scratch.keys.len() < count {
        scratch.keys.resize(count, 0);
    }
    if scratch.vis_idx.len() < count {
        scratch.vis_idx.resize(count, 0);
    }
    if scratch.vis_bits.len() < count {
        scratch.vis_bits.resize(count, 0);
    }

    let (vx, vy, vz) = (view_dir[0], view_dir[1], view_dir[2]);
    let (cx, cy, cz) = (camera_pos[0], camera_pos[1], camera_pos[2]);

    let mut vis_count = 0usize;
    let mut min_bits = u32::MAX;
    let mut max_bits = 0u32;

    for (i, p) in positions.iter().enumerate() {
        let d = vx * (p[0] - cx) + vy * (p[1] - cy) + vz * (p[2] - cz);
        if !(d > NEAR_CULL_Z && d.is_finite()) {
            continue;
        }
        let bits = d.to_bits();
        scratch.vis_idx[vis_count] = i as u32;
        scratch.vis_bits[vis_count] = bits;
        if bits < min_bits {
            min_bits = bits;
        }
        if bits > max_bits {
            max_bits = bits;
        }
        vis_count += 1;
    }

    if vis_count == 0 {
        return 0;
    }
    if max_bits == min_bits {
        out[..vis_count].copy_from_slice(&scratch.vis_idx[..vis_count]);
        return vis_count;
    }

    scratch.counts.fill(0);
    let scale = (SORT_BUCKETS - 1) as f64 / f64::from(max_bits - min_bits);
    for i in 0..vis_count {
        let bucket = (f64::from(max_bits - scratch.vis_bits[i]) * scale) as usize;
        let clamped = bucket.min(SORT_BUCKETS - 1);
        scratch.keys[i] = clamped as u16;
        scratch.counts[clamped] += 1;
    }

    let mut offset = 0u32;
    for c in &mut scratch.counts {
        let count_b = *c;
        *c = offset;
        offset += count_b;
    }

    for i in 0..vis_count {
        let b = usize::from(scratch.keys[i]);
        let dst = scratch.counts[b] as usize;
        out[dst] = scratch.vis_idx[i];
        scratch.counts[b] = (dst + 1) as u32;
    }

    vis_count
}

/// Returns `true` if camera direction changed enough to warrant a depth re-sort.
pub fn view_dir_changed(a: [f32; 3], b: [f32; 3]) -> bool {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < SORT_DIR_DOT_THRESHOLD
}

/// Returns `true` if camera position moved enough relative to `orbit_distance` to re-sort.
pub fn camera_pos_changed(a: [f32; 3], b: [f32; 3], orbit_distance: f32) -> bool {
    let thresh = (orbit_distance * 0.02).max(0.01);
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt() > thresh
}

struct SortRequest {
    generation: u64,
    view_dir: [f32; 3],
    camera_pos: [f32; 3],
}

/// Completed sort buffer delivered by [`AsyncSplatSorter`].
pub struct SortResult {
    pub generation: u64,
    pub visible_count: usize,
    pub indices: Vec<u32>,
    pub view_dir: [f32; 3],
    pub camera_pos: [f32; 3],
}

type WakeCallback = Arc<dyn Fn() + Send + Sync>;

struct SharedSortState {
    positions: Arc<Vec<[f32; 3]>>,
    generation: u64,
    pending: Option<SortRequest>,
    in_flight: bool,
    in_flight_gen: Option<u64>,
    result: Option<SortResult>,
    wake_callback: Option<WakeCallback>,
    shutdown: bool,
}

/// Single-thread background splat sorter coalescing rapid camera drags to the latest pose.
pub struct AsyncSplatSorter {
    shared: Arc<(Mutex<SharedSortState>, Condvar)>,
    join_handle: Option<JoinHandle<()>>,
}

impl AsyncSplatSorter {
    /// Spawn a background depth-sorting worker thread.
    pub fn spawn() -> Self {
        let shared = Arc::new((
            Mutex::new(SharedSortState {
                positions: Arc::new(Vec::new()),
                generation: 0,
                pending: None,
                in_flight: false,
                in_flight_gen: None,
                result: None,
                wake_callback: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let bg = Arc::clone(&shared);
        let join_handle = thread::Builder::new()
            .name("splat-depth-sort".to_string())
            .spawn(move || {
                let mut scratch = SortScratch::default();
                let (lock, cvar) = &*bg;
                loop {
                    let (req, positions) = {
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.pending.is_none() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.shutdown {
                            break;
                        }
                        let req = guard.pending.take().expect("pending checked");
                        guard.in_flight = true;
                        guard.in_flight_gen = Some(req.generation);
                        (req, Arc::clone(&guard.positions))
                    };
                    let mut out = Vec::with_capacity(positions.len());
                    let visible_count = sort_splats_depth(
                        &positions,
                        req.view_dir,
                        req.camera_pos,
                        &mut scratch,
                        &mut out,
                    );
                    let wake_cb = {
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        guard.in_flight = false;
                        guard.in_flight_gen = None;
                        if guard.generation == req.generation {
                            guard.result = Some(SortResult {
                                generation: req.generation,
                                visible_count,
                                indices: out,
                                view_dir: req.view_dir,
                                camera_pos: req.camera_pos,
                            });
                            guard.wake_callback.clone()
                        } else {
                            None
                        }
                    };
                    if let Some(cb) = wake_cb {
                        cb();
                    }
                }
            })
            .expect("spawn splat-depth-sort thread");
        Self {
            shared,
            join_handle: Some(join_handle),
        }
    }

    /// Register a callback invoked (outside the mutex) when a sort for the active generation finishes.
    pub fn set_wake_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.wake_callback = cb;
    }

    /// Return `true` while a sort for the active generation is queued or running.
    pub fn is_in_flight(&self) -> bool {
        let (lock, _) = &*self.shared;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        (guard.in_flight && guard.in_flight_gen == Some(guard.generation))
            || guard.pending.is_some()
    }

    /// Replace the active scene position array and bump `generation`.
    pub fn set_positions(&self, generation: u64, positions: Arc<Vec<[f32; 3]>>) {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.generation = generation;
        guard.positions = positions;
        guard.pending = None;
        guard.result = None;
    }

    /// Request an asynchronous sort for the latest camera pose (superseding any older pending job).
    pub fn request_sort(&self, generation: u64, view_dir: [f32; 3], camera_pos: [f32; 3]) {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.generation != generation {
            return;
        }
        guard.pending = Some(SortRequest {
            generation,
            view_dir,
            camera_pos,
        });
        cvar.notify_one();
    }

    /// Poll for a completed sort result matching `generation` without blocking.
    pub fn try_take_result(&self, generation: u64) -> Option<SortResult> {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard
            .result
            .as_ref()
            .is_some_and(|r| r.generation == generation)
        {
            guard.result.take()
        } else {
            None
        }
    }
}

impl Default for AsyncSplatSorter {
    fn default() -> Self {
        Self::spawn()
    }
}

impl Drop for AsyncSplatSorter {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}
