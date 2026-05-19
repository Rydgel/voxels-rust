use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use winit::dpi::PhysicalSize;
use winit::window::Window;

use crate::camera::Camera;
use crate::voxel::{
    Biome, CHUNK_SIZE, Chunk, ChunkCoord, Voxel, WORLD_RADIUS_CHUNKS, WORLD_SEED, World,
};

mod atlas;
mod bounds;
mod constants;
mod entities;
mod environment;
mod hud;
mod interaction;
mod lod;
mod math;
mod mesh_cache;
mod pipelines;
mod render_targets;
mod runtime;
mod status;
mod workers;

use atlas::create_voxel_atlas;
use bounds::{Aabb, chunk_bounds};
use constants::*;
use entities::{Monster, build_monster_mesh, ground_y_at, update_monster};
use environment::{clear_color_at, environment_at};
use hud::build_hud_vertices;
use interaction::{
    BlockSelection, InteractionParticle, block_hardness, block_interaction_vertices,
    block_particle_color, build_particle_vertices, raycast_block,
    spawn_block_particles as spawn_interaction_particles,
    update_particles as update_interaction_particles,
};
use lod::{
    LodFocus, camera_lod_focus, chunk_coord_at, generation_job_priority, mesh_job_priority,
    mesh_lod_for_chunk,
};
use math::hash_unit;
#[cfg(target_arch = "wasm32")]
use mesh_cache::build_cpu_chunk_mesh;
use mesh_cache::{
    CpuChunkMesh, GpuChunkMesh, lod_cache_stats, mesh_cache_stats, upload_cpu_chunk_mesh,
    upload_dynamic_mesh_buffers, upload_world_meshes,
};
use pipelines::create_render_pipelines;
use render_targets::{
    clamp_surface_size, create_depth_texture, create_post_bind_group, create_scene_texture,
    create_shadow_texture, surface_size,
};
use runtime::{ChunkRuntimeState, chunk_runtime_stats, initial_chunk_runtime};
pub use status::RenderStatus;
#[cfg(not(target_arch = "wasm32"))]
use workers::{GenerationJob, GenerationWorker, MeshJob, MeshWorker};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub lighting: [f32; 3],
    pub texture: [f32; 3],
}

impl Vertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x3,
        3 => Float32x3,
        4 => Float32x3
    ];

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms {
    pub view_projection: [[f32; 4]; 4],
    pub inverse_view_projection: [[f32; 4]; 4],
    pub light_view_projection: [[f32; 4]; 4],
    pub camera_position: [f32; 4],
    pub sun_direction: [f32; 4],
    pub sun_color: [f32; 4],
    pub sky_color: [f32; 4],
    pub horizon_color: [f32; 4],
    pub fog_color: [f32; 4],
    pub environment: [f32; 4],
    pub weather: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct DebugStats {
    pub loaded_chunks: usize,
    pub drawable_chunks: usize,
    pub visible_chunks: usize,
    pub full_lod_chunks: usize,
    pub surface_step_2_chunks: usize,
    pub surface_step_4_chunks: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub camera_eye: Vec3,
    pub camera_target: Vec3,
    pub camera_chunk: ChunkCoord,
    pub target_chunk: ChunkCoord,
    pub stream_chunk: ChunkCoord,
    pub biome: Biome,
    pub free_fly: bool,
    pub grounded: bool,
    pub swimming: bool,
    pub selected_block: PlaceBlock,
    pub pending_generation_jobs: usize,
    pub pending_mesh_jobs: usize,
    pub ready_mesh_uploads: usize,
    pub runtime_queued_generation_chunks: usize,
    pub runtime_generating_chunks: usize,
    pub runtime_loaded_chunks: usize,
    pub runtime_queued_mesh_chunks: usize,
    pub runtime_meshing_chunks: usize,
    pub runtime_ready_cpu_mesh_chunks: usize,
    pub runtime_uploaded_gpu_mesh_chunks: usize,
    pub environment_label: &'static str,
    pub time_of_day: f32,
    pub rain_strength: f32,
    pub lightning: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvironmentPreset {
    Auto,
    ClearDay,
    Sunset,
    Night,
    Storm,
}

impl EnvironmentPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ClearDay => "clear day",
            Self::Sunset => "sunset",
            Self::Night => "night",
            Self::Storm => "storm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControllerMode {
    Player,
    FreeFly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceBlock {
    Stone,
    Dirt,
    Grass,
    Wood,
    Leaves,
    Light,
}

impl PlaceBlock {
    const ALL: [Self; 6] = [
        Self::Stone,
        Self::Dirt,
        Self::Grass,
        Self::Wood,
        Self::Leaves,
        Self::Light,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Stone => "stone",
            Self::Dirt => "dirt",
            Self::Grass => "grass",
            Self::Wood => "wood",
            Self::Leaves => "leaves",
            Self::Light => "lamp",
        }
    }

    fn voxel(self) -> Voxel {
        match self {
            Self::Stone => Voxel::solid(3),
            Self::Dirt => Voxel::solid(2),
            Self::Grass => Voxel::solid(1),
            Self::Wood => Voxel::solid(7),
            Self::Leaves => Voxel::solid(8),
            Self::Light => Voxel::light(),
        }
    }

    fn hud_color(self) -> [f32; 4] {
        match self {
            Self::Stone => [0.56, 0.58, 0.62, 1.0],
            Self::Dirt => [0.48, 0.34, 0.22, 1.0],
            Self::Grass => [0.30, 0.68, 0.26, 1.0],
            Self::Wood => [0.46, 0.26, 0.12, 1.0],
            Self::Leaves => [0.14, 0.48, 0.18, 1.0],
            Self::Light => [1.0, 0.64, 0.16, 1.0],
        }
    }

    fn next(self, direction: i32) -> Self {
        let current = Self::ALL
            .iter()
            .position(|block| *block == self)
            .unwrap_or(0) as i32;
        let next = (current + direction).rem_euclid(Self::ALL.len() as i32) as usize;
        Self::ALL[next]
    }
}

pub struct Renderer {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    max_surface_extent: u32,
    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    _depth_sampler: wgpu::Sampler,
    _scene_texture: wgpu::Texture,
    scene_view: wgpu::TextureView,
    _scene_sampler: wgpu::Sampler,
    _shadow_texture: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    _shadow_sampler: wgpu::Sampler,
    _atlas_texture: wgpu::Texture,
    _atlas_view: wgpu::TextureView,
    _atlas_sampler: wgpu::Sampler,
    sky_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    highlight_pipeline: wgpu::RenderPipeline,
    post_pipeline: wgpu::RenderPipeline,
    hud_pipeline: wgpu::RenderPipeline,
    world: World,
    chunk_runtime: HashMap<ChunkCoord, ChunkRuntimeState>,
    chunk_meshes: HashMap<ChunkCoord, GpuChunkMesh>,
    pending_generation_jobs: VecDeque<ChunkCoord>,
    pending_generation_job_set: HashSet<ChunkCoord>,
    pending_mesh_jobs: VecDeque<ChunkCoord>,
    pending_mesh_job_set: HashSet<ChunkCoord>,
    ready_mesh_uploads: VecDeque<CpuChunkMesh>,
    mesh_generation: u64,
    #[cfg(not(target_arch = "wasm32"))]
    generation_worker: GenerationWorker,
    #[cfg(not(target_arch = "wasm32"))]
    mesh_worker: MeshWorker,
    lod_focus: LodFocus,
    last_visible_chunks: Option<usize>,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    shadow_bind_group: wgpu::BindGroup,
    post_bind_group_layout: wgpu::BindGroupLayout,
    post_bind_group: wgpu::BindGroup,
    camera: Camera,
    controller_mode: ControllerMode,
    vertical_velocity: f32,
    grounded: bool,
    swimming: bool,
    jump_was_down: bool,
    environment_time: f32,
    environment_preset: EnvironmentPreset,
    selected_place_block: PlaceBlock,
    selected_block: Option<BlockSelection>,
    selected_place_valid: bool,
    highlight_mesh: Option<GpuHighlightMesh>,
    mining: bool,
    mining_target: Option<[i32; 3]>,
    mining_progress: f32,
    mining_chip_timer: f32,
    interaction_flash: f32,
    interaction_flash_color: [f32; 4],
    particles: Vec<InteractionParticle>,
    monsters: Vec<Monster>,
    monster_spawn_cursor: u32,
    monster_attack_flash: f32,
}

impl Renderer {
    pub async fn new(window: Arc<Window>) -> Result<Self, Box<dyn std::error::Error>> {
        #[cfg(target_arch = "wasm32")]
        let backends = wgpu::Backends::GL;
        #[cfg(not(target_arch = "wasm32"))]
        let backends = wgpu::Backends::PRIMARY;

        let instance_descriptor = wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        };
        let instance = wgpu::Instance::new(&instance_descriptor);
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await?;

        let limits = if cfg!(target_arch = "wasm32") {
            wgpu::Limits::downlevel_webgl2_defaults()
        } else {
            wgpu::Limits::default()
        };
        let max_surface_extent = limits.max_texture_dimension_2d.max(1);
        let size = surface_size(&window, max_surface_extent);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                ..Default::default()
            })
            .await?;

        let capabilities = surface.get_capabilities(&adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .unwrap_or(capabilities.formats[0]);
        let present_mode = capabilities
            .present_modes
            .iter()
            .copied()
            .find(|mode| *mode == wgpu::PresentMode::AutoVsync)
            .unwrap_or(wgpu::PresentMode::Fifo);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width,
            height: size.height,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode: capabilities.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let camera = Camera::new(config.width as f32 / config.height.max(1) as f32);
        let uniforms = camera.uniforms();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera uniform buffer"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let shadow_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow uniform bind group layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                ],
            });
        let post_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("post bind group layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                ],
            });
        let (shadow_texture, shadow_view) = create_shadow_texture(&device);
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow comparison sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let (depth_texture, depth_view) = create_depth_texture(&device, &config);
        let depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post depth sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let (scene_texture, scene_view) = create_scene_texture(&device, &config);
        let scene_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (atlas_texture, atlas_view, atlas_sampler) = create_voxel_atlas(&device, &queue);

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bind group"),
            layout: &uniform_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&atlas_sampler),
                },
            ],
        });
        let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow uniform bind group"),
            layout: &shadow_uniform_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&atlas_sampler),
                },
            ],
        });
        let post_bind_group = create_post_bind_group(
            &device,
            &post_bind_group_layout,
            &uniform_buffer,
            &scene_view,
            &scene_sampler,
            &depth_view,
            &depth_sampler,
        );

        let render_pipelines = create_render_pipelines(
            &device,
            config.format,
            &uniform_layout,
            &shadow_uniform_layout,
            &post_bind_group_layout,
        );

        let world = World::generate(WORLD_SEED, WORLD_RADIUS_CHUNKS);
        let lod_focus = camera_lod_focus(&camera);
        let (chunk_meshes, mesh_stats) = upload_world_meshes(&device, &world, lod_focus);
        let chunk_runtime = initial_chunk_runtime(&world, &chunk_meshes);
        #[cfg(not(target_arch = "wasm32"))]
        let generation_worker = GenerationWorker::new();
        #[cfg(not(target_arch = "wasm32"))]
        let mesh_worker = MeshWorker::new();

        log::info!(
            "world meshes uploaded: {} generated chunks, {} drawable chunks, {} vertices, {} triangles",
            mesh_stats.loaded_chunks,
            mesh_stats.drawable_chunks,
            mesh_stats.total_vertices,
            mesh_stats.total_triangles
        );

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            max_surface_extent,
            _depth_texture: depth_texture,
            depth_view,
            _depth_sampler: depth_sampler,
            _scene_texture: scene_texture,
            scene_view,
            _scene_sampler: scene_sampler,
            _shadow_texture: shadow_texture,
            shadow_view,
            _shadow_sampler: shadow_sampler,
            _atlas_texture: atlas_texture,
            _atlas_view: atlas_view,
            _atlas_sampler: atlas_sampler,
            sky_pipeline: render_pipelines.sky,
            shadow_pipeline: render_pipelines.shadow,
            pipeline: render_pipelines.voxel,
            water_pipeline: render_pipelines.water,
            highlight_pipeline: render_pipelines.highlight,
            post_pipeline: render_pipelines.post,
            hud_pipeline: render_pipelines.hud,
            world,
            chunk_runtime,
            chunk_meshes,
            pending_generation_jobs: VecDeque::new(),
            pending_generation_job_set: HashSet::new(),
            pending_mesh_jobs: VecDeque::new(),
            pending_mesh_job_set: HashSet::new(),
            ready_mesh_uploads: VecDeque::new(),
            mesh_generation: 0,
            #[cfg(not(target_arch = "wasm32"))]
            generation_worker,
            #[cfg(not(target_arch = "wasm32"))]
            mesh_worker,
            lod_focus,
            last_visible_chunks: None,
            uniform_buffer,
            uniform_bind_group,
            shadow_bind_group,
            post_bind_group_layout,
            post_bind_group,
            camera,
            controller_mode: ControllerMode::Player,
            vertical_velocity: 0.0,
            grounded: false,
            swimming: false,
            jump_was_down: false,
            environment_time: 0.0,
            environment_preset: EnvironmentPreset::Auto,
            selected_place_block: PlaceBlock::Stone,
            selected_block: None,
            selected_place_valid: false,
            highlight_mesh: None,
            mining: false,
            mining_target: None,
            mining_progress: 0.0,
            mining_chip_timer: 0.0,
            interaction_flash: 0.0,
            interaction_flash_color: [1.0, 0.86, 0.24, 1.0],
            particles: Vec::new(),
            monsters: Vec::new(),
            monster_spawn_cursor: 0,
            monster_attack_flash: 0.0,
        })
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }

        let size = clamp_surface_size(size, self.max_surface_extent);
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
        let (depth_texture, depth_view) = create_depth_texture(&self.device, &self.config);
        let (scene_texture, scene_view) = create_scene_texture(&self.device, &self.config);
        self._depth_texture = depth_texture;
        self.depth_view = depth_view;
        self._scene_texture = scene_texture;
        self.scene_view = scene_view;
        self.post_bind_group = create_post_bind_group(
            &self.device,
            &self.post_bind_group_layout,
            &self.uniform_buffer,
            &self.scene_view,
            &self._scene_sampler,
            &self.depth_view,
            &self._depth_sampler,
        );
        self.camera.resize(size.width, size.height);
    }

    pub fn update(&mut self, dt: f32, movement: Movement) {
        self.environment_time += dt;
        self.interaction_flash = (self.interaction_flash - dt).max(0.0);
        self.monster_attack_flash = (self.monster_attack_flash - dt).max(0.0);
        self.update_particles(dt);
        self.update_camera_movement(dt, movement);
        self.update_loaded_chunks();
        self.process_pending_generation_jobs();
        self.process_pending_mesh_uploads();
        self.update_monsters(dt);
        self.update_block_selection();
        self.update_mining(dt);

        let uniforms = self.uniforms();
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    pub fn toggle_controller_mode(&mut self) {
        self.controller_mode = match self.controller_mode {
            ControllerMode::Player => ControllerMode::FreeFly,
            ControllerMode::FreeFly => ControllerMode::Player,
        };
        self.vertical_velocity = 0.0;
        self.grounded = false;
    }

    pub fn set_environment_preset(&mut self, preset: EnvironmentPreset) {
        self.environment_preset = preset;
    }

    pub fn select_place_block(&mut self, block: PlaceBlock) {
        self.selected_place_block = block;
        self.rebuild_interaction_highlight();
    }

    pub fn cycle_place_block(&mut self, direction: i32) {
        if direction == 0 {
            return;
        }

        self.selected_place_block = self.selected_place_block.next(direction.signum());
        self.rebuild_interaction_highlight();
    }

    pub fn set_mining(&mut self, mining: bool) {
        self.mining = mining;
        if !mining {
            self.reset_mining();
        }
    }

    fn update_camera_movement(&mut self, dt: f32, movement: Movement) {
        match self.controller_mode {
            ControllerMode::FreeFly => {
                self.jump_was_down = movement.jump;
                let mut fly_movement = movement;
                if fly_movement.jump {
                    fly_movement.up = (fly_movement.up + 1.0).clamp(-1.0, 1.0);
                }
                self.camera.pan(fly_movement, dt);
            }
            ControllerMode::Player => self.update_player_movement(dt, movement),
        }
    }

    fn update_player_movement(&mut self, dt: f32, movement: Movement) {
        let eye = self.camera.eye();
        if !self.player_collision_ready(eye) {
            self.jump_was_down = movement.jump;
            self.vertical_velocity = 0.0;
            self.grounded = false;
            self.swimming = false;
            self.camera.pan(movement, dt);
            return;
        }

        let in_water = self.player_in_water(eye);
        self.swimming = in_water;
        let mut horizontal = self.camera.horizontal_forward() * movement.forward
            + self.camera.right_direction() * movement.right;
        if horizontal.length_squared() > 0.0 {
            let mut speed = if movement.sprint {
                PLAYER_SPRINT_SPEED
            } else {
                PLAYER_WALK_SPEED
            };
            if in_water {
                speed *= if movement.sprint {
                    PLAYER_WATER_SPRINT_FACTOR
                } else {
                    PLAYER_WATER_SPEED_FACTOR
                };
            }
            horizontal = horizontal.normalize() * speed;
        }

        let jump_pressed = movement.jump && !self.jump_was_down;
        self.jump_was_down = movement.jump;
        if in_water {
            let swim_input = (if movement.jump { 1.0 } else { 0.0 } + movement.up).clamp(-1.0, 1.0);
            self.vertical_velocity = (self.vertical_velocity
                + swim_input * PLAYER_WATER_SWIM_ACCEL * dt
                - PLAYER_WATER_GRAVITY * dt)
                .clamp(-PLAYER_WATER_MAX_SINK_SPEED, PLAYER_WATER_UP_SPEED);
        } else if jump_pressed && self.grounded {
            self.vertical_velocity = PLAYER_JUMP_SPEED;
            self.grounded = false;
        } else {
            self.vertical_velocity =
                (self.vertical_velocity - PLAYER_GRAVITY * dt).max(-PLAYER_MAX_FALL_SPEED);
        }

        let delta = (horizontal + Vec3::Y * self.vertical_velocity) * dt;
        let max_step_distance = delta.x.abs().max(delta.y.abs()).max(delta.z.abs());
        let steps = (max_step_distance / PLAYER_COLLISION_STEP).ceil().max(1.0) as usize;
        let step_delta = delta / steps as f32;

        self.grounded = false;
        for _ in 0..steps {
            if self.move_player_step(step_delta) {
                self.grounded = true;
            }
        }
    }

    fn player_in_water(&self, eye: Vec3) -> bool {
        let feet_y = eye.y - PLAYER_EYE_HEIGHT;
        let samples = [
            Vec3::new(eye.x, feet_y + 0.20, eye.z),
            Vec3::new(eye.x, feet_y + PLAYER_HEIGHT * 0.50, eye.z),
            eye,
        ];

        samples.into_iter().any(|sample| {
            self.world.is_water_at(
                sample.x.floor() as i32,
                sample.y.floor() as i32,
                sample.z.floor() as i32,
            )
        })
    }

    fn move_player_step(&mut self, delta: Vec3) -> bool {
        let mut eye = self.camera.eye();
        let mut grounded = false;

        if delta.x != 0.0 {
            let next = eye + Vec3::X * delta.x;
            if !self.player_collides(next) {
                eye = next;
            }
        }

        if delta.y != 0.0 {
            let next = eye + Vec3::Y * delta.y;
            if self.player_collides(next) {
                if delta.y < 0.0 {
                    grounded = true;
                }
                self.vertical_velocity = 0.0;
            } else {
                eye = next;
            }
        }

        if delta.z != 0.0 {
            let next = eye + Vec3::Z * delta.z;
            if !self.player_collides(next) {
                eye = next;
            }
        }

        self.camera.set_position(eye);
        grounded
    }

    fn player_collision_ready(&self, eye: Vec3) -> bool {
        let min_x = (eye.x - PLAYER_RADIUS).floor() as i32;
        let max_x = (eye.x + PLAYER_RADIUS).floor() as i32;
        let min_z = (eye.z - PLAYER_RADIUS).floor() as i32;
        let max_z = (eye.z + PLAYER_RADIUS).floor() as i32;

        for z in min_z..=max_z {
            for x in min_x..=max_x {
                if !self.world.has_chunk_at_world(x, z) {
                    return false;
                }
            }
        }

        true
    }

    fn player_collides(&self, eye: Vec3) -> bool {
        let feet_y = eye.y - PLAYER_EYE_HEIGHT;
        if feet_y < 0.0 {
            return true;
        }

        let min_x = (eye.x - PLAYER_RADIUS + COLLISION_EPSILON).floor() as i32;
        let max_x = (eye.x + PLAYER_RADIUS - COLLISION_EPSILON).floor() as i32;
        let min_y = (feet_y + COLLISION_EPSILON).floor() as i32;
        let max_y = (feet_y + PLAYER_HEIGHT - COLLISION_EPSILON).floor() as i32;
        let min_z = (eye.z - PLAYER_RADIUS + COLLISION_EPSILON).floor() as i32;
        let max_z = (eye.z + PLAYER_RADIUS - COLLISION_EPSILON).floor() as i32;

        for y in min_y..=max_y {
            for z in min_z..=max_z {
                for x in min_x..=max_x {
                    if self.world.is_solid_at(x, y, z) {
                        return true;
                    }
                }
            }
        }

        false
    }

    fn uniforms(&self) -> Uniforms {
        let mut uniforms = self.camera.uniforms();
        let environment = environment_at(self.environment_time, self.environment_preset);
        let camera_sky_exposure = camera_sky_exposure(&self.world, self.camera.eye());
        let camera_cave = (1.0 - camera_sky_exposure).powf(1.35);
        uniforms.light_view_projection =
            shadow_view_projection(&self.camera, environment.sun_direction).to_cols_array_2d();
        uniforms.camera_position[3] = camera_sky_exposure;
        uniforms.sun_direction = [
            environment.sun_direction.x,
            environment.sun_direction.y,
            environment.sun_direction.z,
            environment.sun_intensity,
        ];
        uniforms.sun_color = [
            environment.sun_color.x,
            environment.sun_color.y,
            environment.sun_color.z,
            1.0,
        ];
        uniforms.sky_color = [
            environment.sky_color.x,
            environment.sky_color.y,
            environment.sky_color.z,
            1.0,
        ];
        uniforms.horizon_color = [
            environment.horizon_color.x,
            environment.horizon_color.y,
            environment.horizon_color.z,
            1.0,
        ];
        uniforms.fog_color = [
            environment.fog_color.x,
            environment.fog_color.y,
            environment.fog_color.z,
            self.underwater_amount(),
        ];
        uniforms.environment = [
            environment.time_of_day,
            environment.ambient_strength,
            environment.fog_strength,
            self.environment_time,
        ];
        uniforms.weather = [
            environment.rain_strength,
            environment.lightning,
            1.0 + environment.rain_strength * 0.75,
            camera_cave,
        ];
        uniforms
    }

    fn underwater_amount(&self) -> f32 {
        let eye = self.camera.eye();
        let water_x = eye.x.floor() as i32;
        let water_y = eye.y.floor() as i32;
        let water_z = eye.z.floor() as i32;
        if self.world.is_water_at(water_x, water_y, water_z) {
            1.0
        } else {
            0.0
        }
    }

    pub fn orbit_camera(&mut self, delta_x: f32, delta_y: f32) {
        self.camera.orbit(delta_x, delta_y);
    }

    pub fn zoom_camera(&mut self, delta: f32) {
        self.camera.zoom(delta);
    }

    fn update_mining(&mut self, dt: f32) {
        if !self.mining {
            return;
        }

        let Some(selection) = self.selected_block else {
            self.reset_mining();
            return;
        };

        if self.mining_target != Some(selection.block) {
            self.mining_target = Some(selection.block);
            self.mining_progress = 0.0;
            self.mining_chip_timer = 0.0;
            self.rebuild_interaction_highlight();
        }

        let Some(voxel) =
            self.world
                .voxel_at(selection.block[0], selection.block[1], selection.block[2])
        else {
            self.reset_mining();
            return;
        };
        let hardness = block_hardness(voxel.material_id());
        self.mining_progress += dt / hardness.max(0.001);
        self.mining_chip_timer += dt;

        if self.mining_chip_timer >= MINING_CHIP_INTERVAL {
            self.mining_chip_timer = 0.0;
            self.spawn_block_particles(
                selection.block,
                block_particle_color(voxel.material_id()),
                2,
            );
        }

        if self.mining_progress >= 1.0 {
            self.spawn_block_particles(
                selection.block,
                block_particle_color(voxel.material_id()),
                18,
            );
            let dirty = self.world.set_voxel_at(
                selection.block[0],
                selection.block[1],
                selection.block[2],
                Voxel::air(),
            );
            self.flash_interaction([1.0, 0.88, 0.24, 1.0]);
            self.reset_mining();
            self.apply_voxel_edit(dirty);
        } else {
            self.rebuild_interaction_highlight();
        }
    }

    pub fn place_selected_block(&mut self) {
        let Some(selection) = self.selected_block else {
            self.flash_interaction([1.0, 0.16, 0.10, 1.0]);
            return;
        };
        if !self.can_place_at(selection.place) {
            self.flash_interaction([1.0, 0.16, 0.10, 1.0]);
            return;
        }

        let particle_color = self.selected_place_block.hud_color();
        self.spawn_block_particles(
            selection.place,
            [particle_color[0], particle_color[1], particle_color[2]],
            12,
        );
        let dirty = self.world.set_voxel_at(
            selection.place[0],
            selection.place[1],
            selection.place[2],
            self.selected_place_block.voxel(),
        );
        self.flash_interaction([0.38, 1.0, 0.38, 1.0]);
        self.apply_voxel_edit(dirty);
    }

    fn apply_voxel_edit(&mut self, dirty: Vec<ChunkCoord>) {
        if dirty.is_empty() {
            return;
        }

        self.mesh_generation = self.mesh_generation.wrapping_add(1);
        self.pending_mesh_jobs.clear();
        self.pending_mesh_job_set.clear();
        self.ready_mesh_uploads.clear();

        for coord in dirty {
            self.enqueue_mesh_job(coord);
        }
        self.prioritize_pending_mesh_jobs(self.lod_focus);
        self.last_visible_chunks = None;
        self.update_block_selection();
    }

    fn update_block_selection(&mut self) {
        let next_selection = raycast_block(
            &self.world,
            self.camera.eye(),
            self.camera.look_direction(),
            BLOCK_REACH,
        );
        let next_valid = next_selection.is_some_and(|selection| self.can_place_at(selection.place));
        if self.selected_block == next_selection && self.selected_place_valid == next_valid {
            return;
        }

        self.selected_block = next_selection;
        self.selected_place_valid = next_valid;
        self.rebuild_interaction_highlight();
    }

    fn rebuild_interaction_highlight(&mut self) {
        self.highlight_mesh = self.selected_block.map(|selection| {
            let vertices = block_interaction_vertices(
                selection,
                self.selected_place_valid,
                self.selected_place_block,
                self.mining_target == Some(selection.block),
                self.mining_progress,
            );
            GpuHighlightMesh {
                vertex_count: vertices.len() as u32,
                vertex_buffer: self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("block interaction vertex buffer"),
                        contents: bytemuck::cast_slice(&vertices),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            }
        });
    }

    fn can_place_at(&self, block: [i32; 3]) -> bool {
        if !self.world.has_chunk_at_world(block[0], block[2]) {
            return false;
        }

        !self.block_intersects_player(block)
    }

    fn block_intersects_player(&self, block: [i32; 3]) -> bool {
        let eye = self.camera.eye();
        let feet_y = eye.y - PLAYER_EYE_HEIGHT;
        let player_min = Vec3::new(eye.x - PLAYER_RADIUS, feet_y, eye.z - PLAYER_RADIUS);
        let player_max = Vec3::new(
            eye.x + PLAYER_RADIUS,
            feet_y + PLAYER_HEIGHT,
            eye.z + PLAYER_RADIUS,
        );
        let block_min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32);
        let block_max = block_min + Vec3::ONE;

        player_min.x < block_max.x
            && player_max.x > block_min.x
            && player_min.y < block_max.y
            && player_max.y > block_min.y
            && player_min.z < block_max.z
            && player_max.z > block_min.z
    }

    fn flash_interaction(&mut self, color: [f32; 4]) {
        self.interaction_flash = INTERACTION_FLASH_SECONDS;
        self.interaction_flash_color = color;
    }

    fn reset_mining(&mut self) {
        let had_progress = self.mining_target.is_some() || self.mining_progress > 0.0;
        self.mining_target = None;
        self.mining_progress = 0.0;
        self.mining_chip_timer = 0.0;
        if had_progress {
            self.rebuild_interaction_highlight();
        }
    }

    fn update_particles(&mut self, dt: f32) {
        update_interaction_particles(&mut self.particles, dt);
    }

    fn spawn_block_particles(&mut self, block: [i32; 3], color: [f32; 3], count: usize) {
        spawn_interaction_particles(&mut self.particles, block, color, count);
    }

    fn update_monsters(&mut self, dt: f32) {
        let player_eye = self.camera.eye();
        let player_feet = player_eye - Vec3::Y * PLAYER_EYE_HEIGHT;
        let world = &self.world;
        self.monsters.retain(|monster| {
            monster.position.distance_squared(player_feet)
                < MONSTER_DESPAWN_DISTANCE * MONSTER_DESPAWN_DISTANCE
                && world.has_chunk_at_world(
                    monster.position.x.floor() as i32,
                    monster.position.z.floor() as i32,
                )
        });

        let time = self.environment_time;
        let mut attack = false;
        for monster in &mut self.monsters {
            update_monster(world, monster, player_feet, dt, time);
            if monster.position.distance_squared(player_feet)
                <= MONSTER_ATTACK_DISTANCE * MONSTER_ATTACK_DISTANCE
                && monster.attack_cooldown <= 0.0
            {
                monster.attack_cooldown = 1.35;
                attack = true;
            }
        }

        if attack {
            self.monster_attack_flash = 0.24;
            self.flash_interaction([1.0, 0.10, 0.06, 1.0]);
        }

        self.spawn_missing_monsters(player_feet);
    }

    fn spawn_missing_monsters(&mut self, player_feet: Vec3) {
        let mut attempts = 0;
        while self.monsters.len() < MONSTER_TARGET_COUNT && attempts < 28 {
            attempts += 1;
            let seed = self
                .world
                .seed()
                .wrapping_add(self.monster_spawn_cursor.wrapping_mul(0x9E37_79B9));
            self.monster_spawn_cursor = self.monster_spawn_cursor.wrapping_add(1);
            let angle = hash_unit(seed ^ 0xAA11_7701) * std::f32::consts::TAU;
            let distance = MONSTER_SPAWN_MIN_DISTANCE
                + hash_unit(seed ^ 0xAA11_7702)
                    * (MONSTER_SPAWN_MAX_DISTANCE - MONSTER_SPAWN_MIN_DISTANCE);
            let world_x = (player_feet.x + angle.cos() * distance).floor() as i32;
            let world_z = (player_feet.z + angle.sin() * distance).floor() as i32;
            if !self.world.has_chunk_at_world(world_x, world_z) {
                continue;
            }

            let Some(ground_y) = ground_y_at(&self.world, world_x, world_z) else {
                continue;
            };
            if self.world.is_water_at(world_x, ground_y + 1, world_z) {
                continue;
            }

            let position = Vec3::new(
                world_x as f32 + 0.5,
                ground_y as f32 + 1.0,
                world_z as f32 + 0.5,
            );
            if position.distance_squared(player_feet)
                < MONSTER_SPAWN_MIN_DISTANCE * MONSTER_SPAWN_MIN_DISTANCE
            {
                continue;
            }

            self.monsters.push(Monster {
                position,
                yaw: angle + std::f32::consts::PI,
                wander_timer: 0.5 + hash_unit(seed ^ 0xAA11_7703) * 2.5,
                wander_angle: hash_unit(seed ^ 0xAA11_7704) * std::f32::consts::TAU,
                seed,
                attack_cooldown: 0.5 + hash_unit(seed ^ 0xAA11_7705),
            });
        }
    }

    fn update_loaded_chunks(&mut self) {
        let stream_center = chunk_coord_at(self.camera.stream_center());
        let lod_focus = camera_lod_focus(&self.camera);

        let update = self.world.recenter(stream_center);
        let lod_focus_changed = self.lod_focus != lod_focus;

        let mut queued_generation = 0;
        for coord in &update.missing {
            if self.enqueue_generation_job(*coord) {
                queued_generation += 1;
            }
        }
        self.prioritize_pending_generation_jobs(lod_focus);

        let has_world_changes =
            queued_generation > 0 || !update.removed.is_empty() || !update.dirty.is_empty();
        if !has_world_changes && !lod_focus_changed {
            return;
        }

        for coord in &update.removed {
            self.chunk_meshes.remove(coord);
            self.chunk_runtime.remove(coord);
            self.pending_generation_job_set.remove(coord);
            self.pending_mesh_job_set.remove(coord);
        }

        if lod_focus_changed || !update.removed.is_empty() {
            self.lod_focus = lod_focus;
            self.mesh_generation = self.mesh_generation.wrapping_add(1);
            self.pending_mesh_jobs.clear();
            self.pending_mesh_job_set.clear();
            self.ready_mesh_uploads.clear();
        } else {
            self.lod_focus = lod_focus;
        }

        self.reset_loaded_chunk_runtime();

        let pending_before = self.pending_mesh_job_set.len();
        for coord in &update.dirty {
            self.enqueue_mesh_job(*coord);
        }

        let chunk_coords = self.world.chunk_coords().collect::<Vec<_>>();
        for coord in chunk_coords {
            let desired_lod = mesh_lod_for_chunk(coord, lod_focus);
            if self
                .chunk_meshes
                .get(&coord)
                .is_some_and(|chunk_mesh| chunk_mesh.lod == desired_lod)
            {
                continue;
            }

            self.enqueue_mesh_job(coord);
        }
        self.prioritize_pending_mesh_jobs(lod_focus);

        let mesh_stats = mesh_cache_stats(&self.chunk_meshes, self.world.chunk_count());
        self.last_visible_chunks = None;
        let queued = self.pending_mesh_job_set.len() - pending_before;
        log::info!(
            "streamed chunks around ({}, {}): {} loaded, {} queued for generation, {} removed, {} queued for background meshing, {} pending mesh, {} drawable, {} vertices, {} triangles",
            stream_center.x,
            stream_center.z,
            mesh_stats.loaded_chunks,
            queued_generation,
            update.removed.len(),
            queued,
            self.pending_mesh_job_set.len(),
            mesh_stats.drawable_chunks,
            mesh_stats.total_vertices,
            mesh_stats.total_triangles
        );
    }

    fn enqueue_generation_job(&mut self, coord: ChunkCoord) -> bool {
        if self.pending_generation_job_set.insert(coord) {
            self.pending_generation_jobs.push_back(coord);
            self.chunk_runtime
                .insert(coord, ChunkRuntimeState::QueuedGeneration);
            true
        } else {
            false
        }
    }

    fn prioritize_pending_generation_jobs(&mut self, lod_focus: LodFocus) {
        let mut jobs = self.pending_generation_jobs.drain(..).collect::<Vec<_>>();
        jobs.sort_by_key(|coord| generation_job_priority(*coord, lod_focus));
        self.pending_generation_jobs = jobs.into();
    }

    fn enqueue_mesh_job(&mut self, coord: ChunkCoord) {
        if self.pending_mesh_job_set.insert(coord) {
            self.pending_mesh_jobs.push_back(coord);
            self.chunk_runtime
                .insert(coord, ChunkRuntimeState::QueuedMesh);
        }
    }

    fn prioritize_pending_mesh_jobs(&mut self, lod_focus: LodFocus) {
        let mut jobs = self.pending_mesh_jobs.drain(..).collect::<Vec<_>>();
        jobs.sort_by_key(|coord| mesh_job_priority(*coord, lod_focus));
        self.pending_mesh_jobs = jobs.into();
    }

    fn process_pending_generation_jobs(&mut self) {
        self.process_generation_jobs();
        self.apply_finished_generation_jobs();
    }

    #[cfg(target_arch = "wasm32")]
    fn process_generation_jobs(&mut self) {
        let mut generated = 0;
        while generated < WEB_CHUNK_GENERATIONS_PER_FRAME {
            let Some(coord) = self.pending_generation_jobs.pop_front() else {
                break;
            };
            if !self.pending_generation_job_set.remove(&coord) {
                continue;
            }
            if !self.world.wants_chunk(coord) {
                self.chunk_runtime.remove(&coord);
                continue;
            }

            self.chunk_runtime
                .insert(coord, ChunkRuntimeState::Generating);
            let chunk = Chunk::generate(coord, self.world.seed());
            self.apply_generated_chunk(chunk);
            generated += 1;
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn apply_finished_generation_jobs(&mut self) {}

    #[cfg(not(target_arch = "wasm32"))]
    fn process_generation_jobs(&mut self) {
        while let Some(coord) = self.pending_generation_jobs.pop_front() {
            if !self.world.wants_chunk(coord) {
                self.pending_generation_job_set.remove(&coord);
                self.chunk_runtime.remove(&coord);
                continue;
            }

            self.chunk_runtime
                .insert(coord, ChunkRuntimeState::Generating);
            self.generation_worker.send(GenerationJob {
                seed: self.world.seed(),
                coord,
            });
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn apply_finished_generation_jobs(&mut self) {
        while let Some(result) = self.generation_worker.try_recv() {
            if !self.pending_generation_job_set.remove(&result.coord) {
                continue;
            }
            if !self.world.wants_chunk(result.coord) {
                self.chunk_runtime.remove(&result.coord);
                continue;
            }
            self.apply_generated_chunk(result.chunk);
        }
    }

    fn apply_generated_chunk(&mut self, chunk: Chunk) {
        let Some(update) = self.world.insert_generated_chunk(chunk) else {
            return;
        };

        self.chunk_runtime
            .insert(update.coord, ChunkRuntimeState::Loaded);
        for coord in update.dirty {
            self.enqueue_mesh_job(coord);
        }
        self.prioritize_pending_mesh_jobs(self.lod_focus);
    }

    fn process_pending_mesh_uploads(&mut self) {
        self.process_pending_mesh_jobs();
        self.upload_ready_meshes();
    }

    #[cfg(target_arch = "wasm32")]
    fn process_pending_mesh_jobs(&mut self) {
        let mut built = 0;
        while built < WEB_MESH_BUILDS_PER_FRAME {
            let Some(coord) = self.pending_mesh_jobs.pop_front() else {
                break;
            };
            if !self.pending_mesh_job_set.remove(&coord) {
                continue;
            }

            let lod = mesh_lod_for_chunk(coord, self.lod_focus);
            self.chunk_runtime.insert(coord, ChunkRuntimeState::Meshing);
            if let Some(chunk_mesh) = self
                .world
                .mesh_snapshot(coord)
                .and_then(|snapshot| build_cpu_chunk_mesh(&snapshot, coord, lod))
            {
                self.chunk_runtime
                    .insert(coord, ChunkRuntimeState::ReadyCpuMesh);
                self.ready_mesh_uploads.push_back(chunk_mesh);
            } else {
                self.chunk_meshes.remove(&coord);
                self.chunk_runtime.insert(coord, ChunkRuntimeState::Loaded);
            }

            built += 1;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn process_pending_mesh_jobs(&mut self) {
        self.dispatch_pending_mesh_jobs();
        self.collect_finished_mesh_jobs();
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn dispatch_pending_mesh_jobs(&mut self) {
        if self.pending_mesh_jobs.is_empty() {
            return;
        }

        let generation = self.mesh_generation;
        while let Some(coord) = self.pending_mesh_jobs.pop_front() {
            let lod = mesh_lod_for_chunk(coord, self.lod_focus);
            if let Some(snapshot) = self.world.mesh_snapshot(coord) {
                self.chunk_runtime.insert(coord, ChunkRuntimeState::Meshing);
                self.mesh_worker.send(MeshJob {
                    generation,
                    snapshot,
                    coord,
                    lod,
                });
            } else {
                self.pending_mesh_job_set.remove(&coord);
                self.chunk_meshes.remove(&coord);
                self.chunk_runtime.remove(&coord);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn collect_finished_mesh_jobs(&mut self) {
        while let Some(result) = self.mesh_worker.try_recv() {
            if result.generation != self.mesh_generation {
                continue;
            }
            if !self.pending_mesh_job_set.remove(&result.coord) {
                continue;
            }

            if let Some(chunk_mesh) = result.chunk_mesh {
                self.chunk_runtime
                    .insert(result.coord, ChunkRuntimeState::ReadyCpuMesh);
                self.ready_mesh_uploads.push_back(chunk_mesh);
            } else {
                self.chunk_meshes.remove(&result.coord);
                self.chunk_runtime
                    .insert(result.coord, ChunkRuntimeState::Loaded);
            }
        }
    }

    fn upload_ready_meshes(&mut self) {
        let mut uploaded = 0;
        while uploaded < MESH_UPLOADS_PER_FRAME {
            let Some(chunk_mesh) = self.ready_mesh_uploads.pop_front() else {
                break;
            };
            let coord = chunk_mesh.coord;

            if let Some(chunk_mesh) = upload_cpu_chunk_mesh(&self.device, chunk_mesh) {
                self.chunk_meshes.insert(chunk_mesh.coord, chunk_mesh);
                self.chunk_runtime
                    .insert(coord, ChunkRuntimeState::UploadedGpuMesh);
            } else {
                self.chunk_meshes.remove(&coord);
                self.chunk_runtime.insert(coord, ChunkRuntimeState::Loaded);
            }

            uploaded += 1;
        }

        if uploaded > 0 {
            self.last_visible_chunks = None;
        }
    }

    fn reset_loaded_chunk_runtime(&mut self) {
        for coord in self.world.chunk_coords() {
            let state = if self.chunk_meshes.contains_key(&coord) {
                ChunkRuntimeState::UploadedGpuMesh
            } else {
                ChunkRuntimeState::Loaded
            };
            self.chunk_runtime.insert(coord, state);
        }
    }

    pub fn render(&mut self) -> RenderStatus {
        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Timeout) => {
                log::warn!("surface frame skipped: timeout");
                return RenderStatus::Skipped;
            }
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                log::warn!("surface frame needs reconfigure");
                return RenderStatus::NeedsReconfigure;
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                log::error!("surface out of memory");
                return RenderStatus::OutOfMemory;
            }
            Err(wgpu::SurfaceError::Other) => {
                log::warn!("surface frame skipped: generic surface error");
                return RenderStatus::Skipped;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("main encoder"),
            });
        let environment = environment_at(self.environment_time, self.environment_preset);
        let light_view_projection = shadow_view_projection(&self.camera, environment.sun_direction);
        let monster_mesh = build_monster_mesh(&self.monsters, self.environment_time);
        let monster_gpu_mesh = upload_dynamic_mesh_buffers(&self.device, "monster", &monster_mesh);

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow render pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.shadow_bind_group, &[]);
            for chunk_mesh in self.chunk_meshes.values() {
                if !chunk_mesh.bounds.is_visible(light_view_projection) {
                    continue;
                }

                let Some(solid) = chunk_mesh.solid.as_ref() else {
                    continue;
                };
                pass.set_vertex_buffer(0, solid.vertex_buffer.slice(..));
                pass.set_index_buffer(solid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..solid.index_count, 0, 0..1);
            }
            if let Some(monsters) = monster_gpu_mesh.as_ref() {
                pass.set_vertex_buffer(0, monsters.vertex_buffer.slice(..));
                pass.set_index_buffer(monsters.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..monsters.index_count, 0, 0..1);
            }
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel render pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color_at(
                            self.environment_time,
                            self.environment_preset,
                        )),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            pass.draw(0..3, 0..1);

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            let view_projection = self.camera.view_projection();
            let mut visible_chunks = 0;
            for chunk_mesh in self.chunk_meshes.values() {
                if !chunk_mesh.bounds.is_visible(view_projection) {
                    continue;
                }

                visible_chunks += 1;
                if let Some(solid) = chunk_mesh.solid.as_ref() {
                    pass.set_vertex_buffer(0, solid.vertex_buffer.slice(..));
                    pass.set_index_buffer(solid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..solid.index_count, 0, 0..1);
                }
            }

            pass.set_pipeline(&self.water_pipeline);
            let mut water_chunks = self
                .chunk_meshes
                .values()
                .filter(|chunk_mesh| chunk_mesh.water.is_some())
                .filter(|chunk_mesh| chunk_mesh.bounds.is_visible(view_projection))
                .collect::<Vec<_>>();
            let camera_eye = self.camera.eye();
            water_chunks.sort_by(|left, right| {
                let left_distance = left.bounds.distance_squared_to(camera_eye);
                let right_distance = right.bounds.distance_squared_to(camera_eye);
                right_distance.total_cmp(&left_distance)
            });
            for chunk_mesh in water_chunks {
                if let Some(water) = chunk_mesh.water.as_ref() {
                    pass.set_vertex_buffer(0, water.vertex_buffer.slice(..));
                    pass.set_index_buffer(water.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..water.index_count, 0, 0..1);
                }
            }

            if let Some(monsters) = monster_gpu_mesh.as_ref() {
                pass.set_pipeline(&self.pipeline);
                pass.set_vertex_buffer(0, monsters.vertex_buffer.slice(..));
                pass.set_index_buffer(monsters.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..monsters.index_count, 0, 0..1);
            }

            if let Some(highlight_mesh) = self.highlight_mesh.as_ref() {
                pass.set_pipeline(&self.highlight_pipeline);
                pass.set_vertex_buffer(0, highlight_mesh.vertex_buffer.slice(..));
                pass.draw(0..highlight_mesh.vertex_count, 0..1);
            }

            let particle_vertices = build_particle_vertices(&self.particles);
            if !particle_vertices.is_empty() {
                let particle_vertex_buffer =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("interaction particle vertex buffer"),
                            contents: bytemuck::cast_slice(&particle_vertices),
                            usage: wgpu::BufferUsages::VERTEX,
                        });
                pass.set_pipeline(&self.highlight_pipeline);
                pass.set_vertex_buffer(0, particle_vertex_buffer.slice(..));
                pass.draw(0..particle_vertices.len() as u32, 0..1);
            }

            let visible_chunks_changed = self.last_visible_chunks != Some(visible_chunks);
            if visible_chunks_changed
                && self.pending_mesh_job_set.is_empty()
                && self.ready_mesh_uploads.is_empty()
            {
                log::info!(
                    "frustum culling: drawing {} of {} chunk meshes",
                    visible_chunks,
                    self.chunk_meshes.len()
                );
            }
            self.last_visible_chunks = Some(visible_chunks);
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post render pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color_at(
                            self.environment_time,
                            self.environment_preset,
                        )),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.post_pipeline);
            pass.set_bind_group(0, &self.post_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        let hud_vertices = build_hud_vertices(
            self.config.width,
            self.config.height,
            self.selected_place_block,
            self.selected_block.is_some(),
            self.selected_place_valid,
            self.interaction_flash / INTERACTION_FLASH_SECONDS,
            self.interaction_flash_color,
        );
        if !hud_vertices.is_empty() {
            let hud_vertex_buffer =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("hud vertex buffer"),
                        contents: bytemuck::cast_slice(&hud_vertices),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hud render pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.hud_pipeline);
            pass.set_vertex_buffer(0, hud_vertex_buffer.slice(..));
            pass.draw(0..hud_vertices.len() as u32, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();
        RenderStatus::Drawn
    }

    pub fn debug_stats(&self) -> DebugStats {
        let mesh_stats = mesh_cache_stats(&self.chunk_meshes, self.world.chunk_count());
        let lod_stats = lod_cache_stats(&self.chunk_meshes);
        let runtime_stats = chunk_runtime_stats(&self.chunk_runtime);
        let camera_eye = self.camera.eye();
        let camera_target = self.camera.lod_center();
        let environment = environment_at(self.environment_time, self.environment_preset);

        DebugStats {
            loaded_chunks: mesh_stats.loaded_chunks,
            drawable_chunks: mesh_stats.drawable_chunks,
            visible_chunks: self.last_visible_chunks.unwrap_or(0),
            full_lod_chunks: lod_stats.full,
            surface_step_2_chunks: lod_stats.surface_step_2,
            surface_step_4_chunks: lod_stats.surface_step_4,
            vertices: mesh_stats.total_vertices,
            triangles: mesh_stats.total_triangles,
            camera_eye,
            camera_target,
            camera_chunk: chunk_coord_at(camera_eye),
            target_chunk: chunk_coord_at(camera_target),
            stream_chunk: chunk_coord_at(self.camera.stream_center()),
            biome: self
                .world
                .biome_at(camera_eye.x.floor() as i32, camera_eye.z.floor() as i32),
            free_fly: self.controller_mode == ControllerMode::FreeFly,
            grounded: self.grounded,
            swimming: self.swimming,
            selected_block: self.selected_place_block,
            pending_generation_jobs: self.pending_generation_job_set.len(),
            pending_mesh_jobs: self.pending_mesh_job_set.len(),
            ready_mesh_uploads: self.ready_mesh_uploads.len(),
            runtime_queued_generation_chunks: runtime_stats.queued_generation,
            runtime_generating_chunks: runtime_stats.generating,
            runtime_loaded_chunks: runtime_stats.loaded,
            runtime_queued_mesh_chunks: runtime_stats.queued_mesh,
            runtime_meshing_chunks: runtime_stats.meshing,
            runtime_ready_cpu_mesh_chunks: runtime_stats.ready_cpu_mesh,
            runtime_uploaded_gpu_mesh_chunks: runtime_stats.uploaded_gpu_mesh,
            environment_label: self.environment_preset.label(),
            time_of_day: environment.time_of_day,
            rain_strength: environment.rain_strength,
            lightning: environment.lightning,
        }
    }
}

struct GpuHighlightMesh {
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
}

fn shadow_view_projection(camera: &Camera, sun_direction: Vec3) -> Mat4 {
    let direction = sun_direction.normalize_or_zero();
    let focus = camera.eye() + camera.horizontal_forward() * SHADOW_FOCUS_DISTANCE;
    let texel_size = (SHADOW_EXTENT * 2.0) / SHADOW_MAP_SIZE as f32;
    let up_seed = if direction.y.abs() > 0.92 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_right = direction.cross(up_seed).normalize();
    let light_up = light_right.cross(direction).normalize();
    let snapped_focus = focus
        + light_right * snap_delta(focus.dot(light_right), texel_size)
        + light_up * snap_delta(focus.dot(light_up), texel_size);
    let light_position = snapped_focus - direction * (SHADOW_DEPTH * 0.5);
    let view = Mat4::look_at_rh(light_position, snapped_focus, light_up);
    let projection = Mat4::orthographic_rh(
        -SHADOW_EXTENT,
        SHADOW_EXTENT,
        -SHADOW_EXTENT,
        SHADOW_EXTENT,
        0.0,
        SHADOW_DEPTH,
    );
    projection * view
}

fn snap_delta(value: f32, step: f32) -> f32 {
    (value / step).round() * step - value
}

fn camera_sky_exposure(world: &World, eye: Vec3) -> f32 {
    let base_x = eye.x.floor() as i32;
    let base_y = eye.y.ceil() as i32;
    let base_z = eye.z.floor() as i32;
    let samples = [
        (0, 0),
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ];
    let mut open_samples = 0.0;

    for (offset_x, offset_z) in samples {
        if column_open_to_sky(world, base_x + offset_x, base_y, base_z + offset_z) {
            open_samples += 1.0;
        }
    }

    let exposure: f32 = open_samples / samples.len() as f32;
    exposure.powf(1.7)
}

fn column_open_to_sky(world: &World, world_x: i32, start_y: i32, world_z: i32) -> bool {
    if !world.has_chunk_at_world(world_x, world_z) {
        return true;
    }

    for y in start_y.clamp(0, CHUNK_SIZE as i32)..CHUNK_SIZE as i32 {
        if world.is_solid_at(world_x, y, world_z) {
            return false;
        }
    }

    true
}

#[derive(Clone, Copy, Default)]
pub struct Movement {
    pub forward: f32,
    pub right: f32,
    pub up: f32,
    pub jump: bool,
    pub sprint: bool,
}
