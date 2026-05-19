#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, mpsc};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;

#[cfg(not(target_arch = "wasm32"))]
use crate::voxel::{Chunk, ChunkCoord, MeshLod, MeshSnapshot};

#[cfg(not(target_arch = "wasm32"))]
use super::mesh_cache::{CpuChunkMesh, build_cpu_chunk_mesh};

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct GenerationWorker {
    sender: mpsc::Sender<GenerationJob>,
    receiver: mpsc::Receiver<GenerationJobResult>,
}

#[cfg(not(target_arch = "wasm32"))]
impl GenerationWorker {
    pub(super) fn new() -> Self {
        let (job_sender, job_receiver) = mpsc::channel::<GenerationJob>();
        let (result_sender, result_receiver) = mpsc::channel::<GenerationJobResult>();
        let job_receiver = Arc::new(Mutex::new(job_receiver));
        let worker_count = thread::available_parallelism()
            .map_or(2, |count| count.get())
            .max(2);

        for _ in 0..worker_count.saturating_sub(1) {
            let job_receiver = job_receiver.clone();
            let result_sender = result_sender.clone();
            let _ = thread::spawn(move || {
                loop {
                    let job = {
                        let Ok(receiver) = job_receiver.lock() else {
                            break;
                        };
                        receiver.recv()
                    };
                    let Ok(job) = job else {
                        break;
                    };
                    let result = GenerationJobResult {
                        coord: job.coord,
                        chunk: Chunk::generate(job.coord, job.seed),
                    };
                    if result_sender.send(result).is_err() {
                        break;
                    }
                }
            });
        }

        Self {
            sender: job_sender,
            receiver: result_receiver,
        }
    }

    pub(super) fn send(&self, job: GenerationJob) {
        if let Err(error) = self.sender.send(job) {
            log::warn!("background generation job dropped: {error}");
        }
    }

    pub(super) fn try_recv(&self) -> Option<GenerationJobResult> {
        self.receiver.try_recv().ok()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct GenerationJob {
    pub(super) seed: u32,
    pub(super) coord: ChunkCoord,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct GenerationJobResult {
    pub(super) coord: ChunkCoord,
    pub(super) chunk: Chunk,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct MeshWorker {
    sender: mpsc::Sender<MeshJob>,
    receiver: mpsc::Receiver<MeshJobResult>,
}

#[cfg(not(target_arch = "wasm32"))]
impl MeshWorker {
    pub(super) fn new() -> Self {
        let (job_sender, job_receiver) = mpsc::channel::<MeshJob>();
        let (result_sender, result_receiver) = mpsc::channel::<MeshJobResult>();
        let job_receiver = Arc::new(Mutex::new(job_receiver));
        let worker_count = thread::available_parallelism()
            .map_or(2, |count| count.get())
            .max(2);

        for _ in 0..worker_count.saturating_sub(1) {
            let job_receiver = job_receiver.clone();
            let result_sender = result_sender.clone();
            let _ = thread::spawn(move || {
                loop {
                    let job = {
                        let Ok(receiver) = job_receiver.lock() else {
                            break;
                        };
                        receiver.recv()
                    };
                    let Ok(job) = job else {
                        break;
                    };
                    let result = MeshJobResult {
                        generation: job.generation,
                        coord: job.coord,
                        chunk_mesh: build_cpu_chunk_mesh(&job.snapshot, job.coord, job.lod),
                    };
                    if result_sender.send(result).is_err() {
                        break;
                    }
                }
            });
        }

        Self {
            sender: job_sender,
            receiver: result_receiver,
        }
    }

    pub(super) fn send(&self, job: MeshJob) {
        if let Err(error) = self.sender.send(job) {
            log::warn!("background mesh job dropped: {error}");
        }
    }

    pub(super) fn try_recv(&self) -> Option<MeshJobResult> {
        self.receiver.try_recv().ok()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct MeshJob {
    pub(super) generation: u64,
    pub(super) snapshot: MeshSnapshot,
    pub(super) coord: ChunkCoord,
    pub(super) lod: MeshLod,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct MeshJobResult {
    pub(super) generation: u64,
    pub(super) coord: ChunkCoord,
    pub(super) chunk_mesh: Option<CpuChunkMesh>,
}
