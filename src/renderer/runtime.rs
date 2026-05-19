use std::collections::HashMap;

use crate::voxel::{ChunkCoord, World};

use super::mesh_cache::GpuChunkMesh;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkRuntimeState {
    QueuedGeneration,
    Generating,
    Loaded,
    QueuedMesh,
    Meshing,
    ReadyCpuMesh,
    UploadedGpuMesh,
}

#[derive(Default)]
pub(super) struct ChunkRuntimeStats {
    pub(super) queued_generation: usize,
    pub(super) generating: usize,
    pub(super) loaded: usize,
    pub(super) queued_mesh: usize,
    pub(super) meshing: usize,
    pub(super) ready_cpu_mesh: usize,
    pub(super) uploaded_gpu_mesh: usize,
}

pub(super) fn initial_chunk_runtime(
    world: &World,
    chunk_meshes: &HashMap<ChunkCoord, GpuChunkMesh>,
) -> HashMap<ChunkCoord, ChunkRuntimeState> {
    world
        .chunk_coords()
        .map(|coord| {
            let state = if chunk_meshes.contains_key(&coord) {
                ChunkRuntimeState::UploadedGpuMesh
            } else {
                ChunkRuntimeState::Loaded
            };
            (coord, state)
        })
        .collect()
}

pub(super) fn chunk_runtime_stats(
    chunk_runtime: &HashMap<ChunkCoord, ChunkRuntimeState>,
) -> ChunkRuntimeStats {
    let mut stats = ChunkRuntimeStats::default();
    for state in chunk_runtime.values() {
        match state {
            ChunkRuntimeState::QueuedGeneration => stats.queued_generation += 1,
            ChunkRuntimeState::Generating => stats.generating += 1,
            ChunkRuntimeState::Loaded => stats.loaded += 1,
            ChunkRuntimeState::QueuedMesh => stats.queued_mesh += 1,
            ChunkRuntimeState::Meshing => stats.meshing += 1,
            ChunkRuntimeState::ReadyCpuMesh => stats.ready_cpu_mesh += 1,
            ChunkRuntimeState::UploadedGpuMesh => stats.uploaded_gpu_mesh += 1,
        }
    }
    stats
}
