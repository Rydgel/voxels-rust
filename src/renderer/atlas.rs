use super::constants::{ATLAS_SIZE, ATLAS_TILE_SIZE, ATLAS_TILES_PER_ROW};

pub(super) fn create_voxel_atlas(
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
