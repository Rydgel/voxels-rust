use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Mutex, mpsc};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use winit::dpi::PhysicalSize;
use winit::window::Window;

use crate::camera::Camera;
use crate::voxel::{
    Biome, CHUNK_SIZE, Chunk, ChunkCoord, ChunkMesh, MeshLod, MeshSnapshot, Voxel,
    WORLD_RADIUS_CHUNKS, WORLD_SEED, World,
};

const MESH_UPLOADS_PER_FRAME: usize = 8;
const BLOCK_REACH: f32 = 96.0;
const PLAYER_RADIUS: f32 = 0.36;
const PLAYER_HEIGHT: f32 = 1.82;
const PLAYER_EYE_HEIGHT: f32 = 1.62;
const PLAYER_WALK_SPEED: f32 = 8.5;
const PLAYER_SPRINT_SPEED: f32 = 14.0;
const PLAYER_GRAVITY: f32 = 24.0;
const PLAYER_JUMP_SPEED: f32 = 8.2;
const PLAYER_MAX_FALL_SPEED: f32 = 54.0;
const PLAYER_COLLISION_STEP: f32 = 0.18;
const COLLISION_EPSILON: f32 = 0.001;
const PLAYER_WATER_SPEED_FACTOR: f32 = 0.52;
const PLAYER_WATER_SPRINT_FACTOR: f32 = 0.72;
const PLAYER_WATER_GRAVITY: f32 = 5.2;
const PLAYER_WATER_SWIM_ACCEL: f32 = 18.0;
const PLAYER_WATER_UP_SPEED: f32 = 6.2;
const PLAYER_WATER_MAX_SINK_SPEED: f32 = 4.6;
const INTERACTION_FLASH_SECONDS: f32 = 0.18;
const PARTICLE_LIFETIME: f32 = 0.55;
const PARTICLE_GRAVITY: f32 = 9.0;
const MINING_CHIP_INTERVAL: f32 = 0.075;
const MONSTER_TARGET_COUNT: usize = 10;
const MONSTER_SPAWN_MIN_DISTANCE: f32 = 22.0;
const MONSTER_SPAWN_MAX_DISTANCE: f32 = 82.0;
const MONSTER_DESPAWN_DISTANCE: f32 = 150.0;
const MONSTER_CHASE_DISTANCE: f32 = 30.0;
const MONSTER_ATTACK_DISTANCE: f32 = 1.55;
const MONSTER_WALK_SPEED: f32 = 1.35;
const MONSTER_CHASE_SPEED: f32 = 2.55;
const SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_EXTENT: f32 = 430.0;
const SHADOW_DEPTH: f32 = 980.0;
const SHADOW_FOCUS_DISTANCE: f32 = 110.0;
#[cfg(target_arch = "wasm32")]
const WEB_CHUNK_GENERATIONS_PER_FRAME: usize = 8;
#[cfg(target_arch = "wasm32")]
const WEB_MESH_BUILDS_PER_FRAME: usize = 4;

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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HudVertex {
    position: [f32; 2],
    color: [f32; 4],
}

impl HudVertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4];

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<HudVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/voxel.wgsl").into()),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadow.wgsl").into()),
        });
        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sky.wgsl").into()),
        });
        let water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/water.wgsl").into()),
        });
        let hud_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hud shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hud.wgsl").into()),
        });
        #[cfg(not(target_arch = "wasm32"))]
        let post_shader_source = include_str!("shaders/post.wgsl");
        #[cfg(target_arch = "wasm32")]
        let post_shader_source = include_str!("shaders/post_web.wgsl");
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post shader"),
            source: wgpu::ShaderSource::Wgsl(post_shader_source.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel pipeline layout"),
            bind_group_layouts: &[&uniform_layout],
            push_constant_ranges: &[],
        });
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow pipeline layout"),
                bind_group_layouts: &[&shadow_uniform_layout],
                push_constant_ranges: &[],
            });
        let post_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post pipeline layout"),
            bind_group_layouts: &[&post_bind_group_layout],
            push_constant_ranges: &[],
        });
        let hud_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud pipeline layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow pipeline"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shadow_shader,
                entry_point: Some("fs_shadow"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 4,
                    slope_scale: 3.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voxel pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let highlight_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("block highlight pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &water_shader,
                entry_point: Some("vs_water"),
                compilation_options: Default::default(),
                buffers: &[Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &water_shader,
                entry_point: Some("fs_water"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let post_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post pipeline"),
            layout: Some(&post_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &post_shader,
                entry_point: Some("vs_post"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_shader,
                entry_point: Some("fs_post"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let hud_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hud pipeline"),
            layout: Some(&hud_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &hud_shader,
                entry_point: Some("vs_hud"),
                compilation_options: Default::default(),
                buffers: &[HudVertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &hud_shader,
                entry_point: Some("fs_hud"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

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
            sky_pipeline,
            shadow_pipeline,
            pipeline,
            water_pipeline,
            highlight_pipeline,
            post_pipeline,
            hud_pipeline,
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
        for particle in &mut self.particles {
            particle.age += dt;
            particle.velocity.y -= PARTICLE_GRAVITY * dt;
            particle.position += particle.velocity * dt;
        }

        self.particles
            .retain(|particle| particle.age < particle.lifetime);
    }

    fn spawn_block_particles(&mut self, block: [i32; 3], color: [f32; 3], count: usize) {
        let base = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32);
        for index in 0..count {
            let seed = block_particle_seed(block, index as i32);
            let local = Vec3::new(
                hash_unit(seed ^ 0xA1B2_C3D4),
                hash_unit(seed ^ 0xB2C3_D4E5),
                hash_unit(seed ^ 0xC3D4_E5F6),
            );
            let direction = (local - Vec3::splat(0.5)).normalize_or_zero();
            let speed = 1.8 + hash_unit(seed ^ 0xD4E5_F607) * 3.2;
            let velocity = direction * speed + Vec3::Y * (1.6 + hash_unit(seed ^ 0xE5F6_0718));
            self.particles.push(InteractionParticle {
                position: base + local,
                velocity,
                age: 0.0,
                lifetime: PARTICLE_LIFETIME * (0.70 + hash_unit(seed ^ 0xF607_1829) * 0.50),
                color,
                size: 0.045 + hash_unit(seed ^ 0x0718_293A) * 0.035,
            });
        }

        if self.particles.len() > 220 {
            let overflow = self.particles.len() - 220;
            self.particles.drain(0..overflow);
        }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkRuntimeState {
    QueuedGeneration,
    Generating,
    Loaded,
    QueuedMesh,
    Meshing,
    ReadyCpuMesh,
    UploadedGpuMesh,
}

#[derive(Default)]
struct ChunkRuntimeStats {
    queued_generation: usize,
    generating: usize,
    loaded: usize,
    queued_mesh: usize,
    meshing: usize,
    ready_cpu_mesh: usize,
    uploaded_gpu_mesh: usize,
}

#[cfg(not(target_arch = "wasm32"))]
struct GenerationWorker {
    sender: mpsc::Sender<GenerationJob>,
    receiver: mpsc::Receiver<GenerationJobResult>,
}

#[cfg(not(target_arch = "wasm32"))]
impl GenerationWorker {
    fn new() -> Self {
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

    fn send(&self, job: GenerationJob) {
        if let Err(error) = self.sender.send(job) {
            log::warn!("background generation job dropped: {error}");
        }
    }

    fn try_recv(&self) -> Option<GenerationJobResult> {
        self.receiver.try_recv().ok()
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct GenerationJob {
    seed: u32,
    coord: ChunkCoord,
}

#[cfg(not(target_arch = "wasm32"))]
struct GenerationJobResult {
    coord: ChunkCoord,
    chunk: Chunk,
}

#[cfg(not(target_arch = "wasm32"))]
struct MeshWorker {
    sender: mpsc::Sender<MeshJob>,
    receiver: mpsc::Receiver<MeshJobResult>,
}

#[cfg(not(target_arch = "wasm32"))]
impl MeshWorker {
    fn new() -> Self {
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

    fn send(&self, job: MeshJob) {
        if let Err(error) = self.sender.send(job) {
            log::warn!("background mesh job dropped: {error}");
        }
    }

    fn try_recv(&self) -> Option<MeshJobResult> {
        self.receiver.try_recv().ok()
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct MeshJob {
    generation: u64,
    snapshot: MeshSnapshot,
    coord: ChunkCoord,
    lod: MeshLod,
}

#[cfg(not(target_arch = "wasm32"))]
struct MeshJobResult {
    generation: u64,
    coord: ChunkCoord,
    chunk_mesh: Option<CpuChunkMesh>,
}

struct GpuChunkMesh {
    coord: ChunkCoord,
    lod: MeshLod,
    bounds: Aabb,
    solid: Option<GpuMeshBuffers>,
    water: Option<GpuMeshBuffers>,
}

struct GpuMeshBuffers {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    vertex_count: usize,
}

struct GpuHighlightMesh {
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
}

struct InteractionParticle {
    position: Vec3,
    velocity: Vec3,
    age: f32,
    lifetime: f32,
    color: [f32; 3],
    size: f32,
}

struct Monster {
    position: Vec3,
    yaw: f32,
    wander_timer: f32,
    wander_angle: f32,
    seed: u32,
    attack_cooldown: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockSelection {
    block: [i32; 3],
    place: [i32; 3],
    face: [i32; 3],
}

struct CpuChunkMesh {
    coord: ChunkCoord,
    lod: MeshLod,
    mesh: ChunkMesh,
}

struct MeshUploadStats {
    loaded_chunks: usize,
    drawable_chunks: usize,
    total_vertices: usize,
    total_triangles: usize,
}

#[derive(Default)]
struct LodCacheStats {
    full: usize,
    surface_step_2: usize,
    surface_step_4: usize,
}

struct Environment {
    time_of_day: f32,
    sun_direction: Vec3,
    sun_color: Vec3,
    sky_color: Vec3,
    horizon_color: Vec3,
    fog_color: Vec3,
    sun_intensity: f32,
    ambient_strength: f32,
    fog_strength: f32,
    rain_strength: f32,
    lightning: f32,
}

fn environment_at(time: f32, preset: EnvironmentPreset) -> Environment {
    let auto_time_of_day = (time * 0.012 + 0.18).fract();
    let time_of_day = match preset {
        EnvironmentPreset::Auto | EnvironmentPreset::Storm => auto_time_of_day,
        EnvironmentPreset::ClearDay => 0.25,
        EnvironmentPreset::Sunset => 0.50,
        EnvironmentPreset::Night => 0.75,
    };
    let angle = time_of_day * std::f32::consts::TAU;
    let sun_height = angle.sin();
    let sun_direction = Vec3::new(angle.cos() * 0.42, -sun_height, -0.68).normalize();
    let daylight = smoothstep(-0.08, 0.28, sun_height);
    let sunset = (1.0 - (sun_height - 0.06).abs() / 0.22).clamp(0.0, 1.0);
    let rain_strength = match preset {
        EnvironmentPreset::ClearDay | EnvironmentPreset::Sunset | EnvironmentPreset::Night => 0.0,
        EnvironmentPreset::Storm => 0.92,
        EnvironmentPreset::Auto => {
            let front_a = (time * 0.0039).sin() * 0.5 + 0.5;
            let front_b = (time * 0.0017 + 2.4).sin() * 0.5 + 0.5;
            let storm_front = smoothstep(0.78, 0.94, front_a * 0.62 + front_b * 0.38);
            let shower_wave = (time * 0.028 + (time * 0.006).sin() * 1.3).sin() * 0.5 + 0.5;
            storm_front * smoothstep(0.34, 0.78, shower_wave)
        }
    };
    let lightning_seed = (time * 0.19 + (time * 0.049).sin() * 2.0).sin() * 0.5 + 0.5;
    let lightning_threshold = if preset == EnvironmentPreset::Storm {
        0.955
    } else {
        0.988
    };
    let lightning_gate = smoothstep(lightning_threshold, 0.998, lightning_seed)
        * smoothstep(0.62, 0.92, rain_strength);
    let lightning_pulse = (1.0 - (time * 6.0).fract()).powf(18.0) * lightning_gate;

    let moonlight = (1.0 - daylight) * (1.0 - sunset * 0.55);
    let sky_color = Vec3::new(0.020, 0.030, 0.070)
        .lerp(Vec3::new(0.58, 0.70, 0.88), daylight)
        .lerp(Vec3::new(0.95, 0.48, 0.28), sunset * 0.35)
        .lerp(Vec3::new(0.16, 0.18, 0.22), rain_strength * 0.45)
        .lerp(Vec3::new(0.72, 0.78, 0.90), lightning_pulse * 0.55);
    let horizon_color = Vec3::new(0.050, 0.055, 0.095)
        .lerp(Vec3::new(0.72, 0.80, 0.88), daylight)
        .lerp(Vec3::new(1.00, 0.58, 0.34), sunset * 0.55)
        .lerp(Vec3::new(0.22, 0.24, 0.28), rain_strength * 0.42)
        .lerp(Vec3::new(0.82, 0.86, 0.96), lightning_pulse * 0.45);
    let sun_color = Vec3::new(1.12, 1.02, 0.82)
        .lerp(Vec3::new(1.00, 0.47, 0.24), sunset * 0.75)
        .lerp(Vec3::new(0.42, 0.52, 0.78), moonlight)
        .lerp(Vec3::new(0.76, 0.82, 0.95), rain_strength * 0.35)
        .lerp(Vec3::new(1.0, 1.0, 1.0), lightning_pulse * 0.75);
    let fog_color = horizon_color
        .lerp(sky_color, 0.45)
        .lerp(Vec3::new(0.035, 0.045, 0.075), moonlight * 0.55)
        .lerp(Vec3::new(0.18, 0.20, 0.23), rain_strength * 0.36);

    Environment {
        time_of_day,
        sun_direction,
        sun_color,
        sky_color,
        horizon_color,
        fog_color,
        sun_intensity: (daylight + moonlight * 0.18) * (1.0 - rain_strength * 0.32)
            + lightning_pulse * 0.75,
        ambient_strength: (0.10 + daylight * 0.88 + moonlight * 0.08)
            * (1.0 - rain_strength * 0.22)
            + lightning_pulse * 0.38,
        fog_strength: 0.18 + daylight * 0.54 + sunset * 0.16 + rain_strength * 0.24,
        rain_strength,
        lightning: lightning_pulse,
    }
}

fn clear_color_at(time: f32, preset: EnvironmentPreset) -> wgpu::Color {
    let environment = environment_at(time, preset);
    wgpu::Color {
        r: environment.sky_color.x as f64,
        g: environment.sky_color.y as f64,
        b: environment.sky_color.z as f64,
        a: 1.0,
    }
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LodFocus {
    eye: ChunkCoord,
    target: ChunkCoord,
}

fn upload_world_meshes(
    device: &wgpu::Device,
    world: &World,
    lod_focus: LodFocus,
) -> (HashMap<ChunkCoord, GpuChunkMesh>, MeshUploadStats) {
    let chunk_meshes = world
        .chunk_coords()
        .filter_map(|coord| {
            upload_chunk_mesh(device, world, coord, lod_focus).map(|chunk_mesh| (coord, chunk_mesh))
        })
        .collect::<HashMap<_, _>>();
    let stats = mesh_cache_stats(&chunk_meshes, world.chunk_count());

    (chunk_meshes, stats)
}

fn upload_chunk_mesh(
    device: &wgpu::Device,
    world: &World,
    coord: ChunkCoord,
    lod_focus: LodFocus,
) -> Option<GpuChunkMesh> {
    let lod = mesh_lod_for_chunk(coord, lod_focus);
    let snapshot = world.mesh_snapshot(coord)?;
    let chunk_mesh = build_cpu_chunk_mesh(&snapshot, coord, lod)?;
    upload_cpu_chunk_mesh(device, chunk_mesh)
}

fn build_cpu_chunk_mesh(
    snapshot: &MeshSnapshot,
    coord: ChunkCoord,
    lod: MeshLod,
) -> Option<CpuChunkMesh> {
    let mesh = snapshot.chunk_mesh(coord, lod)?;
    Some(CpuChunkMesh { coord, lod, mesh })
}

fn upload_cpu_chunk_mesh(device: &wgpu::Device, chunk_mesh: CpuChunkMesh) -> Option<GpuChunkMesh> {
    let coord = chunk_mesh.coord;
    let solid = upload_mesh_buffers(device, coord, "solid", &chunk_mesh.mesh.mesh);
    let water = upload_mesh_buffers(device, coord, "water", &chunk_mesh.mesh.water_mesh);

    if solid.is_none() && water.is_none() {
        return None;
    }

    Some(GpuChunkMesh {
        coord,
        lod: chunk_mesh.lod,
        bounds: chunk_bounds(coord),
        solid,
        water,
    })
}

fn upload_mesh_buffers(
    device: &wgpu::Device,
    coord: ChunkCoord,
    layer: &str,
    mesh: &crate::voxel::Mesh,
) -> Option<GpuMeshBuffers> {
    if mesh.indices.is_empty() {
        return None;
    }

    let vertex_label = format!("chunk ({}, {}) {layer} vertex buffer", coord.x, coord.z);
    let index_label = format!("chunk ({}, {}) {layer} index buffer", coord.x, coord.z);

    Some(GpuMeshBuffers {
        vertex_count: mesh.vertices.len(),
        index_count: mesh.indices.len() as u32,
        vertex_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&vertex_label),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }),
        index_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&index_label),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        }),
    })
}

fn upload_dynamic_mesh_buffers(
    device: &wgpu::Device,
    label: &str,
    mesh: &crate::voxel::Mesh,
) -> Option<GpuMeshBuffers> {
    if mesh.indices.is_empty() {
        return None;
    }

    Some(GpuMeshBuffers {
        vertex_count: mesh.vertices.len(),
        index_count: mesh.indices.len() as u32,
        vertex_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label} vertex buffer")),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }),
        index_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label} index buffer")),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        }),
    })
}

fn mesh_lod_for_chunk(coord: ChunkCoord, focus: LodFocus) -> MeshLod {
    let distance = distance_to_lod_path(coord, focus);

    if distance <= 2.75 {
        MeshLod::Full
    } else if distance <= 4.5 {
        MeshLod::Surface { step: 2 }
    } else {
        MeshLod::Surface { step: 4 }
    }
}

fn mesh_job_priority(coord: ChunkCoord, focus: LodFocus) -> (u8, u32, u32) {
    let lod = mesh_lod_for_chunk(coord, focus);
    let lod_priority = match lod {
        MeshLod::Full => 0,
        MeshLod::Surface { step: 2 } => 1,
        MeshLod::Surface { .. } => 2,
    };
    let path_distance = (distance_to_lod_path(coord, focus) * 100.0).round() as u32;
    let target_distance = chunk_manhattan_distance(coord, focus.target);

    (lod_priority, path_distance, target_distance)
}

fn generation_job_priority(coord: ChunkCoord, focus: LodFocus) -> (u32, u32, u8, u32) {
    let target_distance = chunk_manhattan_distance(coord, focus.target);
    let path_distance = (distance_to_lod_path(coord, focus) * 100.0).round() as u32;
    let lod_priority = match mesh_lod_for_chunk(coord, focus) {
        MeshLod::Full => 0,
        MeshLod::Surface { step: 2 } => 1,
        MeshLod::Surface { .. } => 2,
    };
    let stable_tie_breaker = chunk_spiral_tie_breaker(coord, focus.target);

    (
        target_distance,
        path_distance,
        lod_priority,
        stable_tie_breaker,
    )
}

fn chunk_manhattan_distance(left: ChunkCoord, right: ChunkCoord) -> u32 {
    left.x.abs_diff(right.x) + left.z.abs_diff(right.z)
}

fn chunk_spiral_tie_breaker(coord: ChunkCoord, center: ChunkCoord) -> u32 {
    let dx = coord.x - center.x;
    let dz = coord.z - center.z;
    let ring = dx.unsigned_abs().max(dz.unsigned_abs());
    let side_offset = if dz == -(ring as i32) {
        dx + ring as i32
    } else if dx == ring as i32 {
        2 * ring as i32 + dz + ring as i32
    } else if dz == ring as i32 {
        4 * ring as i32 + ring as i32 - dx
    } else {
        6 * ring as i32 + ring as i32 - dz
    };

    ring * ring * 8 + side_offset.max(0) as u32
}

fn distance_to_lod_path(coord: ChunkCoord, focus: LodFocus) -> f32 {
    let [px, pz] = chunk_center(coord);
    let [ax, az] = chunk_center(focus.eye);
    let [bx, bz] = chunk_center(focus.target);
    let abx = bx - ax;
    let abz = bz - az;
    let apx = px - ax;
    let apz = pz - az;
    let length_squared = abx * abx + abz * abz;

    if length_squared <= f32::EPSILON {
        return (apx * apx + apz * apz).sqrt();
    }

    let t = ((apx * abx + apz * abz) / length_squared).clamp(0.0, 1.0);
    let closest_x = ax + abx * t;
    let closest_z = az + abz * t;
    let dx = px - closest_x;
    let dz = pz - closest_z;

    (dx * dx + dz * dz).sqrt()
}

fn chunk_center(coord: ChunkCoord) -> [f32; 2] {
    [coord.x as f32 + 0.5, coord.z as f32 + 0.5]
}

fn chunk_coord_at(position: Vec3) -> ChunkCoord {
    ChunkCoord::from_world(position.x.floor() as i32, position.z.floor() as i32)
}

fn camera_lod_focus(camera: &Camera) -> LodFocus {
    LodFocus {
        eye: chunk_coord_at(camera.eye()),
        target: chunk_coord_at(camera.lod_center()),
    }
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

fn update_monster(world: &World, monster: &mut Monster, player_feet: Vec3, dt: f32, time: f32) {
    monster.attack_cooldown = (monster.attack_cooldown - dt).max(0.0);
    let to_player = Vec3::new(
        player_feet.x - monster.position.x,
        0.0,
        player_feet.z - monster.position.z,
    );
    let player_distance = to_player.length();
    let chasing = player_distance < MONSTER_CHASE_DISTANCE;
    let desired = if chasing && player_distance > 0.15 {
        to_player / player_distance
    } else {
        monster.wander_timer -= dt;
        if monster.wander_timer <= 0.0 {
            let turn_seed = monster.seed
                ^ (time.to_bits()).rotate_left(7)
                ^ ((monster.position.x.floor() as i32 as u32).wrapping_mul(0x85EB_CA6B))
                ^ ((monster.position.z.floor() as i32 as u32).wrapping_mul(0xC2B2_AE35));
            monster.wander_angle = hash_unit(turn_seed) * std::f32::consts::TAU;
            monster.wander_timer = 1.2 + hash_unit(turn_seed ^ 0x51AB_7701) * 2.8;
        }

        Vec3::new(monster.wander_angle.cos(), 0.0, monster.wander_angle.sin())
    };
    let speed = if chasing {
        MONSTER_CHASE_SPEED
    } else {
        MONSTER_WALK_SPEED
    };
    let wobble = 0.82 + (time * 5.5 + monster.seed as f32 * 0.001).sin() * 0.08;
    let delta = desired * speed * wobble * dt;
    monster.yaw = desired.z.atan2(desired.x);
    monster.position = move_monster(world, monster.position, delta);
}

fn move_monster(world: &World, position: Vec3, delta: Vec3) -> Vec3 {
    let mut next = position;
    let x_step = Vec3::new(delta.x, 0.0, 0.0);
    if !monster_collides(world, next + x_step) {
        next += x_step;
    }
    let z_step = Vec3::new(0.0, 0.0, delta.z);
    if !monster_collides(world, next + z_step) {
        next += z_step;
    }

    let world_x = next.x.floor() as i32;
    let world_z = next.z.floor() as i32;
    if let Some(ground_y) = ground_y_at(world, world_x, world_z) {
        let target_y = ground_y as f32 + 1.0;
        if (target_y - next.y).abs() <= 1.6 && !world.is_water_at(world_x, ground_y + 1, world_z) {
            next.y = target_y;
        }
    }

    next
}

fn monster_collides(world: &World, position: Vec3) -> bool {
    let radius = 0.34;
    let min_x = (position.x - radius).floor() as i32;
    let max_x = (position.x + radius).floor() as i32;
    let min_y = position.y.floor() as i32;
    let max_y = (position.y + 1.45).floor() as i32;
    let min_z = (position.z - radius).floor() as i32;
    let max_z = (position.z + radius).floor() as i32;

    for y in min_y..=max_y {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                if world.is_solid_at(x, y, z) || world.is_water_at(x, y, z) {
                    return true;
                }
            }
        }
    }

    false
}

fn ground_y_at(world: &World, world_x: i32, world_z: i32) -> Option<i32> {
    if !world.has_chunk_at_world(world_x, world_z) {
        return None;
    }

    for y in (0..CHUNK_SIZE as i32 - 1).rev() {
        if world.is_solid_at(world_x, y, world_z) && !world.is_solid_at(world_x, y + 1, world_z) {
            return Some(y);
        }
    }

    None
}

fn mesh_cache_stats(
    chunk_meshes: &HashMap<ChunkCoord, GpuChunkMesh>,
    loaded_chunks: usize,
) -> MeshUploadStats {
    MeshUploadStats {
        loaded_chunks,
        drawable_chunks: chunk_meshes.len(),
        total_vertices: chunk_meshes
            .values()
            .map(|chunk_mesh| {
                chunk_mesh
                    .solid
                    .as_ref()
                    .map_or(0, |mesh| mesh.vertex_count)
                    + chunk_mesh
                        .water
                        .as_ref()
                        .map_or(0, |mesh| mesh.vertex_count)
            })
            .sum(),
        total_triangles: chunk_meshes
            .values()
            .map(|chunk_mesh| {
                chunk_mesh
                    .solid
                    .as_ref()
                    .map_or(0, |mesh| mesh.index_count as usize / 3)
                    + chunk_mesh
                        .water
                        .as_ref()
                        .map_or(0, |mesh| mesh.index_count as usize / 3)
            })
            .sum(),
    }
}

fn initial_chunk_runtime(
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

fn chunk_runtime_stats(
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

fn lod_cache_stats(chunk_meshes: &HashMap<ChunkCoord, GpuChunkMesh>) -> LodCacheStats {
    let mut stats = LodCacheStats::default();
    for chunk_mesh in chunk_meshes.values() {
        match chunk_mesh.lod {
            MeshLod::Full => stats.full += 1,
            MeshLod::Surface { step: 2 } => stats.surface_step_2 += 1,
            MeshLod::Surface { step: 4 } => stats.surface_step_4 += 1,
            MeshLod::Surface { .. } => {}
        }
    }
    stats
}

#[derive(Clone, Copy)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    fn distance_squared_to(self, point: Vec3) -> f32 {
        self.center().distance_squared(point)
    }

    fn is_visible(self, view_projection: Mat4) -> bool {
        let corners = [
            Vec3::new(self.min.x, self.min.y, self.min.z),
            Vec3::new(self.max.x, self.min.y, self.min.z),
            Vec3::new(self.min.x, self.max.y, self.min.z),
            Vec3::new(self.max.x, self.max.y, self.min.z),
            Vec3::new(self.min.x, self.min.y, self.max.z),
            Vec3::new(self.max.x, self.min.y, self.max.z),
            Vec3::new(self.min.x, self.max.y, self.max.z),
            Vec3::new(self.max.x, self.max.y, self.max.z),
        ];
        let clip_corners = corners.map(|corner| view_projection * corner.extend(1.0));

        !all_outside(&clip_corners, |x, _, _, w| x < -w)
            && !all_outside(&clip_corners, |x, _, _, w| x > w)
            && !all_outside(&clip_corners, |_, y, _, w| y < -w)
            && !all_outside(&clip_corners, |_, y, _, w| y > w)
            && !all_outside(&clip_corners, |_, _, z, w| z < -w)
            && !all_outside(&clip_corners, |_, _, z, w| z > w)
    }
}

fn all_outside(corners: &[glam::Vec4; 8], outside: impl Fn(f32, f32, f32, f32) -> bool) -> bool {
    corners
        .iter()
        .all(|corner| outside(corner.x, corner.y, corner.z, corner.w))
}

fn raycast_block(
    world: &World,
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
) -> Option<BlockSelection> {
    if direction.length_squared() <= f32::EPSILON {
        return None;
    }

    let direction = direction.normalize();
    let mut block = [
        origin.x.floor() as i32,
        origin.y.floor() as i32,
        origin.z.floor() as i32,
    ];
    let mut previous = block;
    let step = [
        direction.x.signum() as i32,
        direction.y.signum() as i32,
        direction.z.signum() as i32,
    ];
    let mut t_max = [
        ray_axis_t_max(origin.x, direction.x, block[0], step[0]),
        ray_axis_t_max(origin.y, direction.y, block[1], step[1]),
        ray_axis_t_max(origin.z, direction.z, block[2], step[2]),
    ];
    let t_delta = [
        ray_axis_t_delta(direction.x),
        ray_axis_t_delta(direction.y),
        ray_axis_t_delta(direction.z),
    ];
    let mut traveled = 0.0;

    while traveled <= max_distance {
        if world.is_solid_at(block[0], block[1], block[2]) {
            return Some(BlockSelection {
                block,
                place: previous,
                face: [
                    (previous[0] - block[0]).clamp(-1, 1),
                    (previous[1] - block[1]).clamp(-1, 1),
                    (previous[2] - block[2]).clamp(-1, 1),
                ],
            });
        }

        previous = block;
        let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };
        traveled = t_max[axis];
        block[axis] += step[axis];
        t_max[axis] += t_delta[axis];
    }

    None
}

fn ray_axis_t_max(origin: f32, direction: f32, block: i32, step: i32) -> f32 {
    if step == 0 {
        return f32::INFINITY;
    }

    let boundary = if step > 0 {
        block as f32 + 1.0
    } else {
        block as f32
    };
    ((boundary - origin) / direction).max(0.0)
}

fn ray_axis_t_delta(direction: f32) -> f32 {
    if direction.abs() <= f32::EPSILON {
        f32::INFINITY
    } else {
        1.0 / direction.abs()
    }
}

fn block_interaction_vertices(
    selection: BlockSelection,
    place_valid: bool,
    selected_block: PlaceBlock,
    mining: bool,
    mining_progress: f32,
) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(96);
    let face_color = if place_valid {
        [1.0, 0.92, 0.18]
    } else {
        [1.0, 0.18, 0.12]
    };
    let block_color = if place_valid {
        [0.72, 0.78, 0.84]
    } else {
        [1.0, 0.14, 0.10]
    };
    let swatch = selected_block.hud_color();
    let ghost_color = if place_valid {
        [swatch[0], swatch[1], swatch[2]]
    } else {
        [1.0, 0.14, 0.10]
    };

    append_block_edges(&mut vertices, selection.block, 0.012, block_color);
    append_face_outline(&mut vertices, selection.block, selection.face, face_color);
    if mining {
        append_crack_overlay(
            &mut vertices,
            selection.block,
            selection.face,
            mining_progress,
            [1.0, 0.96, 0.72],
        );
    }
    append_block_edges(&mut vertices, selection.place, 0.020, ghost_color);
    if !place_valid {
        append_face_cross(&mut vertices, selection.place, [1.0, 0.12, 0.10]);
    }

    vertices
}

fn append_block_edges(vertices: &mut Vec<Vertex>, block: [i32; 3], inflate: f32, color: [f32; 3]) {
    let min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32) - Vec3::splat(inflate);
    let max = min + Vec3::splat(1.0 + inflate * 2.0);
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    for (start, end) in edges {
        push_highlight_line(vertices, corners[start], corners[end], color);
    }
}

fn append_face_outline(
    vertices: &mut Vec<Vertex>,
    block: [i32; 3],
    face: [i32; 3],
    color: [f32; 3],
) {
    let normal = Vec3::new(face[0] as f32, face[1] as f32, face[2] as f32);
    if normal.length_squared() <= f32::EPSILON {
        return;
    }

    let min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32);
    let max = min + Vec3::ONE;
    let offset = normal * 0.030;
    let (a, b, c, d) = if face[0] != 0 {
        let x = if face[0] > 0 { max.x } else { min.x };
        (
            Vec3::new(x, min.y, min.z) + offset,
            Vec3::new(x, max.y, min.z) + offset,
            Vec3::new(x, max.y, max.z) + offset,
            Vec3::new(x, min.y, max.z) + offset,
        )
    } else if face[1] != 0 {
        let y = if face[1] > 0 { max.y } else { min.y };
        (
            Vec3::new(min.x, y, min.z) + offset,
            Vec3::new(max.x, y, min.z) + offset,
            Vec3::new(max.x, y, max.z) + offset,
            Vec3::new(min.x, y, max.z) + offset,
        )
    } else {
        let z = if face[2] > 0 { max.z } else { min.z };
        (
            Vec3::new(min.x, min.y, z) + offset,
            Vec3::new(max.x, min.y, z) + offset,
            Vec3::new(max.x, max.y, z) + offset,
            Vec3::new(min.x, max.y, z) + offset,
        )
    };

    push_highlight_line(vertices, a, b, color);
    push_highlight_line(vertices, b, c, color);
    push_highlight_line(vertices, c, d, color);
    push_highlight_line(vertices, d, a, color);
    push_highlight_line(vertices, a, c, multiply_rgb(color, 0.62));
    push_highlight_line(vertices, b, d, multiply_rgb(color, 0.62));
}

fn append_face_cross(vertices: &mut Vec<Vertex>, block: [i32; 3], color: [f32; 3]) {
    let min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32) - Vec3::splat(0.025);
    let max = min + Vec3::splat(1.05);
    push_highlight_line(
        vertices,
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, max.y, max.z),
        color,
    );
    push_highlight_line(
        vertices,
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, max.z),
        color,
    );
    push_highlight_line(
        vertices,
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, min.y, max.z),
        color,
    );
}

fn append_crack_overlay(
    vertices: &mut Vec<Vertex>,
    block: [i32; 3],
    face: [i32; 3],
    progress: f32,
    color: [f32; 3],
) {
    let progress = progress.clamp(0.0, 1.0);
    if progress <= 0.02 {
        return;
    }

    let corners = face_corners(block, face, 0.045);
    let Some([a, b, c, d]) = corners else {
        return;
    };
    let center = (a + b + c + d) * 0.25;
    let amount = (progress * 6.0).ceil() as usize;
    let cracks = [
        (center, mix_vec3(a, b, 0.38)),
        (center, mix_vec3(b, c, 0.45)),
        (center, mix_vec3(c, d, 0.52)),
        (center, mix_vec3(d, a, 0.58)),
        (mix_vec3(a, c, 0.28), mix_vec3(a, c, 0.72)),
        (mix_vec3(b, d, 0.32), mix_vec3(b, d, 0.70)),
    ];

    for (index, (start, end)) in cracks.into_iter().enumerate() {
        if index >= amount {
            break;
        }
        push_highlight_line(
            vertices,
            start,
            end,
            multiply_rgb(color, 0.65 + progress * 0.35),
        );
    }
}

fn face_corners(block: [i32; 3], face: [i32; 3], offset: f32) -> Option<[Vec3; 4]> {
    let normal = Vec3::new(face[0] as f32, face[1] as f32, face[2] as f32);
    if normal.length_squared() <= f32::EPSILON {
        return None;
    }

    let min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32);
    let max = min + Vec3::ONE;
    let offset = normal * offset;
    Some(if face[0] != 0 {
        let x = if face[0] > 0 { max.x } else { min.x };
        [
            Vec3::new(x, min.y, min.z) + offset,
            Vec3::new(x, max.y, min.z) + offset,
            Vec3::new(x, max.y, max.z) + offset,
            Vec3::new(x, min.y, max.z) + offset,
        ]
    } else if face[1] != 0 {
        let y = if face[1] > 0 { max.y } else { min.y };
        [
            Vec3::new(min.x, y, min.z) + offset,
            Vec3::new(max.x, y, min.z) + offset,
            Vec3::new(max.x, y, max.z) + offset,
            Vec3::new(min.x, y, max.z) + offset,
        ]
    } else {
        let z = if face[2] > 0 { max.z } else { min.z };
        [
            Vec3::new(min.x, min.y, z) + offset,
            Vec3::new(max.x, min.y, z) + offset,
            Vec3::new(max.x, max.y, z) + offset,
            Vec3::new(min.x, max.y, z) + offset,
        ]
    })
}

fn build_particle_vertices(particles: &[InteractionParticle]) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(particles.len() * 24);
    for particle in particles {
        let life = (particle.age / particle.lifetime.max(0.001)).clamp(0.0, 1.0);
        let color = multiply_rgb(particle.color, 1.0 - life * 0.55);
        append_particle_cube(
            &mut vertices,
            particle.position,
            particle.size * (1.0 - life * 0.35),
            color,
        );
    }

    vertices
}

fn append_particle_cube(vertices: &mut Vec<Vertex>, center: Vec3, half_size: f32, color: [f32; 3]) {
    let min = center - Vec3::splat(half_size);
    let max = center + Vec3::splat(half_size);
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    for (start, end) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        push_highlight_line(vertices, corners[start], corners[end], color);
    }
}

fn push_highlight_line(vertices: &mut Vec<Vertex>, start: Vec3, end: Vec3, color: [f32; 3]) {
    for point in [start, end] {
        vertices.push(Vertex {
            position: point.to_array(),
            normal: [0.0, 1.0, 0.0],
            color,
            lighting: [1.0, 1.0, 0.0],
            texture: [0.0, 0.0, 15.0],
        });
    }
}

fn multiply_rgb(color: [f32; 3], amount: f32) -> [f32; 3] {
    [
        (color[0] * amount).clamp(0.0, 1.0),
        (color[1] * amount).clamp(0.0, 1.0),
        (color[2] * amount).clamp(0.0, 1.0),
    ]
}

fn mix_vec3(left: Vec3, right: Vec3, amount: f32) -> Vec3 {
    left + (right - left) * amount.clamp(0.0, 1.0)
}

fn block_hardness(material: u8) -> f32 {
    match material {
        1 | 5 | 6 => 0.45,
        2 => 0.32,
        3 => 1.15,
        4 => 1.30,
        7 => 0.85,
        8 => 0.28,
        9..=12 => 1.65,
        14 => 0.40,
        _ => 0.65,
    }
}

fn block_particle_color(material: u8) -> [f32; 3] {
    match material {
        1 => [0.30, 0.68, 0.26],
        2 => [0.48, 0.34, 0.22],
        3 => [0.56, 0.58, 0.62],
        4 => [0.64, 0.66, 0.70],
        5 => [0.86, 0.78, 0.50],
        6 => [0.88, 0.92, 0.94],
        7 => [0.46, 0.26, 0.12],
        8 => [0.14, 0.48, 0.18],
        9 => [0.08, 0.08, 0.09],
        10 => [0.86, 0.43, 0.22],
        11 => [0.74, 0.63, 0.48],
        12 => [0.98, 0.74, 0.20],
        14 => [1.0, 0.64, 0.16],
        _ => [0.72, 0.68, 0.58],
    }
}

fn block_particle_seed(block: [i32; 3], index: i32) -> u32 {
    (block[0] as u32).wrapping_mul(0x9E37_79B9)
        ^ (block[1] as u32).wrapping_mul(0xC2B2_AE35)
        ^ (block[2] as u32).wrapping_mul(0x85EB_CA6B)
        ^ (index as u32).wrapping_mul(0x27D4_EB2D)
}

fn hash_unit(mut value: u32) -> f32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7FEB_352D);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846C_A68B);
    value ^= value >> 16;
    value as f32 / u32::MAX as f32
}

fn build_monster_mesh(monsters: &[Monster], time: f32) -> crate::voxel::Mesh {
    let mut vertices = Vec::with_capacity(monsters.len() * 160);
    let mut indices = Vec::with_capacity(monsters.len() * 240);

    for monster in monsters {
        let bob = (time * 5.8 + monster.seed as f32 * 0.007).sin() * 0.045;
        let base = monster.position + Vec3::Y * bob;
        let forward = Vec3::new(monster.yaw.cos(), 0.0, monster.yaw.sin());
        let right = Vec3::new(-forward.z, 0.0, forward.x);

        append_entity_box(
            &mut vertices,
            &mut indices,
            base + Vec3::new(-0.24, 0.18, -0.18),
            base + Vec3::new(-0.06, 0.62, 0.18),
            [0.12, 0.22, 0.16],
            19.0,
        );
        append_entity_box(
            &mut vertices,
            &mut indices,
            base + Vec3::new(0.06, 0.18, -0.18),
            base + Vec3::new(0.24, 0.62, 0.18),
            [0.12, 0.22, 0.16],
            19.0,
        );
        append_entity_box(
            &mut vertices,
            &mut indices,
            base + Vec3::new(-0.34, 0.56, -0.26),
            base + Vec3::new(0.34, 1.18, 0.26),
            [0.22, 0.54, 0.30],
            19.0,
        );
        append_entity_box(
            &mut vertices,
            &mut indices,
            base + Vec3::new(-0.25, 1.10, -0.23),
            base + Vec3::new(0.25, 1.52, 0.23),
            [0.18, 0.42, 0.25],
            19.0,
        );

        for side in [-1.0, 1.0] {
            let eye_center = base + Vec3::Y * 1.34 + forward * 0.245 + right * side * 0.105;
            append_entity_box(
                &mut vertices,
                &mut indices,
                eye_center - Vec3::splat(0.035),
                eye_center + Vec3::splat(0.035),
                [1.0, 0.16, 0.08],
                15.0,
            );
        }
    }

    crate::voxel::Mesh { vertices, indices }
}

fn append_entity_box(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    color: [f32; 3],
    tile: f32,
) {
    let faces = [
        (
            [
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(max.x, max.y, min.z),
            ],
            [1.0, 0.0, 0.0],
        ),
        (
            [
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(min.x, min.y, min.z),
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(min.x, max.y, max.z),
            ],
            [-1.0, 0.0, 0.0],
        ),
        (
            [
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(min.x, max.y, max.z),
            ],
            [0.0, 1.0, 0.0],
        ),
        (
            [
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(min.x, min.y, min.z),
            ],
            [0.0, -1.0, 0.0],
        ),
        (
            [
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(min.x, max.y, max.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(max.x, min.y, max.z),
            ],
            [0.0, 0.0, 1.0],
        ),
        (
            [
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(min.x, min.y, min.z),
            ],
            [0.0, 0.0, -1.0],
        ),
    ];

    for (corners, normal) in faces {
        let base_index = vertices.len() as u32;
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (corner, uv) in corners.into_iter().zip(uvs) {
            vertices.push(Vertex {
                position: corner.to_array(),
                normal,
                color,
                lighting: [0.82, 1.0, 0.0],
                texture: [uv[0], uv[1], tile],
            });
        }
        indices.extend_from_slice(&[
            base_index,
            base_index + 1,
            base_index + 2,
            base_index,
            base_index + 2,
            base_index + 3,
        ]);
    }
}

fn build_hud_vertices(
    width: u32,
    height: u32,
    selected_block: PlaceBlock,
    has_selection: bool,
    place_valid: bool,
    flash: f32,
    flash_color: [f32; 4],
) -> Vec<HudVertex> {
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let mut vertices = Vec::with_capacity(420);
    let width = width as f32;
    let height = height as f32;
    add_crosshair(
        &mut vertices,
        width,
        height,
        has_selection,
        place_valid,
        flash,
        flash_color,
    );
    add_hotbar(&mut vertices, width, height, selected_block);
    add_selected_block_label(&mut vertices, width, height, selected_block);
    vertices
}

fn add_crosshair(
    vertices: &mut Vec<HudVertex>,
    width: f32,
    height: f32,
    has_selection: bool,
    place_valid: bool,
    flash: f32,
    flash_color: [f32; 4],
) {
    let center_x = width * 0.5;
    let center_y = height * 0.5;
    let scale = (height / 900.0).clamp(0.85, 1.25);
    let pulse = flash.clamp(0.0, 1.0);
    let gap = (5.0 + pulse * 4.0) * scale;
    let length = (13.0 + pulse * 7.0) * scale;
    let thickness = 2.0_f32.max((2.0 + pulse * 1.5) * scale);

    let shadow = [0.0, 0.0, 0.0, 0.42];
    let base_line = if has_selection {
        if place_valid {
            [1.0, 0.92, 0.32, 0.92]
        } else {
            [1.0, 0.22, 0.14, 0.92]
        }
    } else {
        [0.92, 0.96, 1.0, 0.86]
    };
    let line = mix_rgba(base_line, flash_color, pulse);
    for offset in [1.0, 0.0] {
        let color = if offset > 0.0 { shadow } else { line };
        let cx = center_x + offset;
        let cy = center_y + offset;
        add_rect_px(
            vertices,
            width,
            height,
            cx - thickness * 0.5,
            cy - gap - length,
            thickness,
            length,
            color,
        );
        add_rect_px(
            vertices,
            width,
            height,
            cx - thickness * 0.5,
            cy + gap,
            thickness,
            length,
            color,
        );
        add_rect_px(
            vertices,
            width,
            height,
            cx - gap - length,
            cy - thickness * 0.5,
            length,
            thickness,
            color,
        );
        add_rect_px(
            vertices,
            width,
            height,
            cx + gap,
            cy - thickness * 0.5,
            length,
            thickness,
            color,
        );
    }
}

fn add_hotbar(vertices: &mut Vec<HudVertex>, width: f32, height: f32, selected_block: PlaceBlock) {
    let scale = (width / 960.0).clamp(0.72, 1.0);
    let slot = 46.0 * scale;
    let gap = 8.0 * scale;
    let total_width =
        slot * PlaceBlock::ALL.len() as f32 + gap * (PlaceBlock::ALL.len() - 1) as f32;
    let start_x = (width - total_width) * 0.5;
    let y = height - 28.0 * scale - slot;

    add_rect_px(
        vertices,
        width,
        height,
        start_x - 10.0 * scale,
        y - 10.0 * scale,
        total_width + 20.0 * scale,
        slot + 20.0 * scale,
        [0.025, 0.030, 0.036, 0.58],
    );

    for (index, block) in PlaceBlock::ALL.into_iter().enumerate() {
        let x = start_x + index as f32 * (slot + gap);
        let selected = block == selected_block;
        let border = if selected {
            [1.0, 0.86, 0.36, 0.98]
        } else {
            [0.55, 0.62, 0.68, 0.58]
        };
        let fill = if selected {
            [0.16, 0.15, 0.10, 0.82]
        } else {
            [0.055, 0.065, 0.078, 0.74]
        };
        let border_size = if selected { 4.0 * scale } else { 2.0 * scale };

        add_rect_px(vertices, width, height, x, y, slot, slot, fill);
        add_border_px(
            vertices,
            width,
            height,
            x,
            y,
            slot,
            slot,
            border_size,
            border,
        );

        let swatch_margin = 11.0 * scale;
        let swatch = slot - swatch_margin * 2.0;
        add_rect_px(
            vertices,
            width,
            height,
            x + swatch_margin,
            y + swatch_margin,
            swatch,
            swatch,
            block.hud_color(),
        );
        add_rect_px(
            vertices,
            width,
            height,
            x + swatch_margin,
            y + swatch_margin,
            swatch,
            3.0 * scale,
            [1.0, 1.0, 1.0, if selected { 0.30 } else { 0.16 }],
        );
    }
}

fn add_selected_block_label(
    vertices: &mut Vec<HudVertex>,
    width: f32,
    height: f32,
    selected_block: PlaceBlock,
) {
    let scale = (width / 960.0).clamp(0.72, 1.0);
    let text_scale = (3.0 * scale).max(2.0);
    let label = selected_block.label();
    let text_width = label.len() as f32 * 6.0 * text_scale;
    let swatch = 14.0 * scale;
    let padding_x = 10.0 * scale;
    let panel_width = padding_x * 3.0 + swatch + text_width;
    let panel_height = 24.0 * scale;
    let x = (width - panel_width) * 0.5;
    let y = height - 92.0 * scale;

    add_rect_px(
        vertices,
        width,
        height,
        x,
        y,
        panel_width,
        panel_height,
        [0.025, 0.030, 0.036, 0.62],
    );
    add_border_px(
        vertices,
        width,
        height,
        x,
        y,
        panel_width,
        panel_height,
        1.5 * scale,
        [0.52, 0.60, 0.66, 0.55],
    );
    add_rect_px(
        vertices,
        width,
        height,
        x + padding_x,
        y + (panel_height - swatch) * 0.5,
        swatch,
        swatch,
        selected_block.hud_color(),
    );
    add_text_px(
        vertices,
        width,
        height,
        label,
        x + padding_x * 2.0 + swatch,
        y + (panel_height - 7.0 * text_scale) * 0.5,
        text_scale,
        [0.88, 0.94, 1.0, 0.86],
    );
}

fn add_text_px(
    vertices: &mut Vec<HudVertex>,
    screen_width: f32,
    screen_height: f32,
    text: &str,
    x: f32,
    y: f32,
    scale: f32,
    color: [f32; 4],
) {
    let mut cursor_x = x;
    for character in text.chars() {
        if character == ' ' {
            cursor_x += 4.0 * scale;
            continue;
        }

        let Some(glyph) = glyph_pattern(character) else {
            cursor_x += 6.0 * scale;
            continue;
        };

        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if bits & (1 << (4 - col)) == 0 {
                    continue;
                }

                add_rect_px(
                    vertices,
                    screen_width,
                    screen_height,
                    cursor_x + col as f32 * scale,
                    y + row as f32 * scale,
                    scale,
                    scale,
                    color,
                );
            }
        }
        cursor_x += 6.0 * scale;
    }
}

fn glyph_pattern(character: char) -> Option<[u8; 7]> {
    Some(match character {
        'a' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'd' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'e' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'g' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'i' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111,
        ],
        'l' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'm' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'n' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'o' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'p' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'r' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        's' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        't' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'v' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'w' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        _ => return None,
    })
}

fn mix_rgba(left: [f32; 4], right: [f32; 4], amount: f32) -> [f32; 4] {
    let amount = amount.clamp(0.0, 1.0);
    [
        left[0] + (right[0] - left[0]) * amount,
        left[1] + (right[1] - left[1]) * amount,
        left[2] + (right[2] - left[2]) * amount,
        left[3] + (right[3] - left[3]) * amount,
    ]
}

fn add_border_px(
    vertices: &mut Vec<HudVertex>,
    screen_width: f32,
    screen_height: f32,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    thickness: f32,
    color: [f32; 4],
) {
    add_rect_px(
        vertices,
        screen_width,
        screen_height,
        x,
        y,
        width,
        thickness,
        color,
    );
    add_rect_px(
        vertices,
        screen_width,
        screen_height,
        x,
        y + height - thickness,
        width,
        thickness,
        color,
    );
    add_rect_px(
        vertices,
        screen_width,
        screen_height,
        x,
        y,
        thickness,
        height,
        color,
    );
    add_rect_px(
        vertices,
        screen_width,
        screen_height,
        x + width - thickness,
        y,
        thickness,
        height,
        color,
    );
}

fn add_rect_px(
    vertices: &mut Vec<HudVertex>,
    screen_width: f32,
    screen_height: f32,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    color: [f32; 4],
) {
    let left = pixel_to_clip_x(x, screen_width);
    let right = pixel_to_clip_x(x + width, screen_width);
    let top = pixel_to_clip_y(y, screen_height);
    let bottom = pixel_to_clip_y(y + height, screen_height);
    let corners = [
        HudVertex {
            position: [left, top],
            color,
        },
        HudVertex {
            position: [right, top],
            color,
        },
        HudVertex {
            position: [right, bottom],
            color,
        },
        HudVertex {
            position: [left, bottom],
            color,
        },
    ];
    vertices.extend_from_slice(&[
        corners[0], corners[1], corners[2], corners[0], corners[2], corners[3],
    ]);
}

fn pixel_to_clip_x(x: f32, screen_width: f32) -> f32 {
    x / screen_width * 2.0 - 1.0
}

fn pixel_to_clip_y(y: f32, screen_height: f32) -> f32 {
    1.0 - y / screen_height * 2.0
}

fn chunk_bounds(coord: ChunkCoord) -> Aabb {
    let horizontal_padding = CHUNK_SIZE as f32 * 2.0;
    let vertical_padding = CHUNK_SIZE as f32;
    let min = Vec3::new(
        (coord.x * CHUNK_SIZE as i32) as f32 - horizontal_padding,
        -vertical_padding,
        (coord.z * CHUNK_SIZE as i32) as f32 - horizontal_padding,
    );

    Aabb {
        min,
        max: Vec3::new(
            ((coord.x + 1) * CHUNK_SIZE as i32) as f32 + horizontal_padding,
            CHUNK_SIZE as f32 + vertical_padding,
            ((coord.z + 1) * CHUNK_SIZE as i32) as f32 + horizontal_padding,
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderStatus {
    Drawn,
    NeedsReconfigure,
    OutOfMemory,
    Skipped,
}

#[derive(Clone, Copy, Default)]
pub struct Movement {
    pub forward: f32,
    pub right: f32,
    pub up: f32,
    pub jump: bool,
    pub sprint: bool,
}

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;
const ATLAS_TILE_SIZE: u32 = 16;
const ATLAS_TILES_PER_ROW: u32 = 5;
const ATLAS_SIZE: u32 = ATLAS_TILE_SIZE * ATLAS_TILES_PER_ROW;

fn create_depth_texture(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth texture"),
        size: wgpu::Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_scene_texture(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene color texture"),
        size: wgpu::Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_voxel_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
    let atlas = generate_voxel_atlas();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel texture atlas"),
        size: wgpu::Extent3d {
            width: ATLAS_SIZE,
            height: ATLAS_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &atlas,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(ATLAS_SIZE * 4),
            rows_per_image: Some(ATLAS_SIZE),
        },
        wgpu::Extent3d {
            width: ATLAS_SIZE,
            height: ATLAS_SIZE,
            depth_or_array_layers: 1,
        },
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("voxel atlas sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    (texture, view, sampler)
}

fn generate_voxel_atlas() -> Vec<u8> {
    let mut pixels = vec![0; (ATLAS_SIZE * ATLAS_SIZE * 4) as usize];
    for tile in 0..(ATLAS_TILES_PER_ROW * ATLAS_TILES_PER_ROW) {
        for y in 0..ATLAS_TILE_SIZE {
            for x in 0..ATLAS_TILE_SIZE {
                let color = atlas_texel(tile, x, y);
                let tile_x = tile % ATLAS_TILES_PER_ROW;
                let tile_y = tile / ATLAS_TILES_PER_ROW;
                let px = tile_x * ATLAS_TILE_SIZE + x;
                let py = tile_y * ATLAS_TILE_SIZE + y;
                let index = ((py * ATLAS_SIZE + px) * 4) as usize;
                pixels[index..index + 4].copy_from_slice(&color);
            }
        }
    }

    pixels
}

fn atlas_texel(tile: u32, x: u32, y: u32) -> [u8; 4] {
    let noise = hash3(tile, x, y);
    let fine = ((noise & 0xff) as i16 - 128) / 10;
    let coarse = (((hash3(tile + 17, x / 4, y / 4) & 0xff) as i16 - 128) / 7) + fine;
    let mut alpha = 255;
    let mut color = match tile {
        0 => shade([74, 164, 62], coarse),
        1 => {
            if y < 4 {
                shade([82, 154, 56], coarse)
            } else {
                shade([104, 78, 48], coarse)
            }
        }
        2 => shade([109, 76, 48], coarse),
        3 => shade([126, 128, 130], coarse),
        4 => shade([156, 158, 164], coarse),
        5 => shade([184, 164, 98], coarse),
        6 => shade([220, 228, 232], coarse / 2),
        7 => {
            let stripe = if x % 5 == 0 { -24 } else { 0 };
            shade([98, 58, 30], coarse + stripe)
        }
        8 => {
            let ring = (((x as i32 - 8).abs() + (y as i32 - 8).abs()) % 5) as i16 * 5;
            shade([126, 82, 42], coarse + ring)
        }
        9 => {
            let leaf = if noise & 7 == 0 { 28 } else { 0 };
            shade([44, 118, 48], coarse + leaf)
        }
        10 => ore_texel([88, 88, 92], [24, 24, 26], noise, coarse),
        11 => ore_texel([128, 126, 122], [206, 99, 54], noise, coarse),
        12 => shade([138, 126, 106], coarse),
        13 => ore_texel([130, 126, 108], [244, 188, 64], noise, coarse),
        14 => shade([44, 118, 150], coarse / 2),
        15 => {
            let center = (x as i32 - 8).abs().max((y as i32 - 8).abs());
            let glow = (8 - center).max(0) as i16 * 12;
            shade([230, 142, 44], coarse + glow)
        }
        16 => {
            alpha = grass_cutout_alpha(x, y, noise);
            let blade = if alpha > 0 && (x + y + (noise & 3)) % 5 == 0 {
                30
            } else {
                0
            };
            shade([72, 142, 42], coarse + blade)
        }
        17 => {
            alpha = shrub_cutout_alpha(x, y, noise);
            let twig = if x.abs_diff(y) < 2 || x + y > 24 {
                26
            } else {
                -6
            };
            shade([112, 82, 42], coarse + twig)
        }
        18 => {
            let speck = if noise % 11 < 3 { 18 } else { -4 };
            shade([118, 116, 108], coarse + speck)
        }
        19 => {
            let mottled = if noise % 7 < 3 { 18 } else { -10 };
            shade([42, 116, 64], coarse + mottled)
        }
        _ => shade([188, 146, 88], coarse),
    };

    if x == 0 || y == 0 || x == ATLAS_TILE_SIZE - 1 || y == ATLAS_TILE_SIZE - 1 {
        color = shade(color, -10);
    }

    [color[0], color[1], color[2], alpha]
}

fn grass_cutout_alpha(x: u32, y: u32, noise: u32) -> u8 {
    if y < 2 {
        return 255;
    }

    let center = ATLAS_TILE_SIZE as i32 / 2;
    let x = x as i32;
    let y = y as i32;
    let height = y as f32 / (ATLAS_TILE_SIZE - 1) as f32;
    let sway = ((noise >> 4) & 3) as i32 - 1;
    let blades = [
        (center - 5, center - 3, 13),
        (center - 2, center - 1 + sway, 15),
        (center + 2, center + sway, 14),
        (center + 5, center + 3, 12),
    ];

    for (base_x, tip_x, blade_height) in blades {
        if y > blade_height {
            continue;
        }

        let t = y as f32 / blade_height as f32;
        let blade_x = base_x as f32 + (tip_x - base_x) as f32 * t;
        let width = 1.65 - height * 0.85;
        if (x as f32 - blade_x).abs() <= width {
            return 255;
        }
    }

    0
}

fn shrub_cutout_alpha(x: u32, y: u32, noise: u32) -> u8 {
    let center = (ATLAS_TILE_SIZE / 2) as i32;
    let x = x as i32;
    let y = y as i32;
    let lower_clump = ((x - center).pow(2) as f32 * 0.75 + (y - 6).pow(2) as f32 * 1.25) < 34.0;
    let upper_clump =
        ((x - center + 3).pow(2) as f32 * 0.95 + (y - 11).pow(2) as f32 * 1.15) < 18.0;
    let twig_a = (x - y / 2 - 2).abs() <= 1 && y <= 14;
    let twig_b = (x + y / 2 - 15).abs() <= 1 && y <= 13;
    let ragged_gap = noise % 9 == 0 && y > 4;

    if (lower_clump || upper_clump || twig_a || twig_b) && !ragged_gap {
        255
    } else {
        0
    }
}

fn ore_texel(base: [u8; 3], ore: [u8; 3], noise: u32, shade_amount: i16) -> [u8; 3] {
    if noise % 19 < 3 {
        shade(ore, shade_amount / 2)
    } else {
        shade(base, shade_amount)
    }
}

fn shade(color: [u8; 3], amount: i16) -> [u8; 3] {
    [
        (color[0] as i16 + amount).clamp(0, 255) as u8,
        (color[1] as i16 + amount).clamp(0, 255) as u8,
        (color[2] as i16 + amount).clamp(0, 255) as u8,
    ]
}

fn hash3(seed: u32, x: u32, y: u32) -> u32 {
    let mut value = seed
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(x.wrapping_mul(0x85EB_CA6B))
        .wrapping_add(y.wrapping_mul(0xC2B2_AE35));
    value ^= value >> 16;
    value = value.wrapping_mul(0x7FEB_352D);
    value ^ (value >> 15)
}

fn create_post_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    scene_view: &wgpu::TextureView,
    scene_sampler: &wgpu::Sampler,
    depth_view: &wgpu::TextureView,
    depth_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("post bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(scene_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(depth_sampler),
            },
        ],
    })
}

fn create_shadow_texture(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow map"),
        size: wgpu::Extent3d {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn surface_size(window: &Window, max_extent: u32) -> PhysicalSize<u32> {
    clamp_surface_size(window.inner_size(), max_extent)
}

fn clamp_surface_size(size: PhysicalSize<u32>, max_extent: u32) -> PhysicalSize<u32> {
    let width = size.width.max(1);
    let height = size.height.max(1);
    let longest = width.max(height);

    if longest <= max_extent {
        return PhysicalSize::new(width, height);
    }

    let scale = max_extent as f64 / longest as f64;
    let clamped = PhysicalSize::new(
        ((width as f64 * scale).round() as u32).clamp(1, max_extent),
        ((height as f64 * scale).round() as u32).clamp(1, max_extent),
    );
    log::warn!(
        "surface size clamped from {}x{} to {}x{} for backend limit {}",
        width,
        height,
        clamped.width,
        clamped.height,
        max_extent
    );
    clamped
}
