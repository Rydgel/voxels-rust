# Voxels Engine

A low-level, web-ready Rust voxel engine prototype built with `wgpu` and `winit`.

## Why this stack

- `wgpu` keeps the renderer close to modern graphics APIs while still compiling to the browser. The web build currently uses the WebGL2 backend for broad compatibility.
- `winit` gives one window/event model for native and web.
- The voxel world is separated from rendering so chunk generation, greedy meshing, meshlets, GPU culling, compression, and streaming can evolve independently.

## Run Native

```sh
cargo run
```

## Run Web

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk
NO_COLOR=false trunk serve --open
```

## Controls

- Drag with the left mouse button to orbit the camera.
- Scroll to zoom.
- `W/A/S/D`, `Z/Q/S/D`, or arrow keys pan across the world.
- `Space`/`E` moves up.
- `Shift`/`Ctrl`/`C` moves down.

## Current Engine Shape

- Generates a seeded `13 x 13` field of `32 x 32 x 32` chunks around the camera.
- Builds a greedy mesh across chunk boundaries, so hidden internal cube faces are removed and adjacent faces merge into larger quads.
- Uses distance-based chunk LOD: near chunks keep full greedy voxel meshes, while farther chunks use coarse terrain surface meshes.
- Uploads one indexed GPU mesh per chunk, ready for streaming and culling.
- Frustum-culls chunk meshes before issuing draw calls.
- Streams the loaded `13 x 13` chunk window around the camera as it crosses chunk boundaries.
- Uses depth testing, per-face normals, and a camera uniform.

Next good steps are LOD transition skirts/morphing, async generation/meshing, texture arrays or bindless material tables, occlusion culling, and indirect drawing.
