pub(super) fn ore_noise(world_x: i32, y: f32, world_z: i32, scale: f32, seed: u32) -> f32 {
    let primary = value_noise_3d(
        world_x as f32 * scale,
        y * scale * 1.35,
        world_z as f32 * scale,
        seed,
    );
    let shape = value_noise_3d(
        world_x as f32 * scale * 2.7 + 41.0,
        y * scale * 2.0 - 17.0,
        world_z as f32 * scale * 2.7 - 29.0,
        seed ^ 0x5EED_BEEF,
    );

    primary * 0.7 + shape * 0.3
}

pub(super) fn ridge_noise(x: f32, z: f32, seed: u32) -> f32 {
    1.0 - value_noise(x, z, seed).abs()
}

pub(super) fn value_noise_3d(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let z0 = z.floor() as i32;
    let tx = smoothstep(x - x0 as f32);
    let ty = smoothstep(y - y0 as f32);
    let tz = smoothstep(z - z0 as f32);

    let x00 = lerp(
        random_unit_3d(x0, y0, z0, seed),
        random_unit_3d(x0 + 1, y0, z0, seed),
        tx,
    );
    let x10 = lerp(
        random_unit_3d(x0, y0 + 1, z0, seed),
        random_unit_3d(x0 + 1, y0 + 1, z0, seed),
        tx,
    );
    let x01 = lerp(
        random_unit_3d(x0, y0, z0 + 1, seed),
        random_unit_3d(x0 + 1, y0, z0 + 1, seed),
        tx,
    );
    let x11 = lerp(
        random_unit_3d(x0, y0 + 1, z0 + 1, seed),
        random_unit_3d(x0 + 1, y0 + 1, z0 + 1, seed),
        tx,
    );
    let y0 = lerp(x00, x10, ty);
    let y1 = lerp(x01, x11, ty);

    lerp(y0, y1, tz) * 2.0 - 1.0
}

pub(super) fn value_noise(x: f32, z: f32, seed: u32) -> f32 {
    let x0 = x.floor() as i32;
    let z0 = z.floor() as i32;
    let tx = smoothstep(x - x0 as f32);
    let tz = smoothstep(z - z0 as f32);

    let a = random_unit(x0, z0, seed);
    let b = random_unit(x0 + 1, z0, seed);
    let c = random_unit(x0, z0 + 1, seed);
    let d = random_unit(x0 + 1, z0 + 1, seed);
    let x1 = lerp(a, b, tx);
    let x2 = lerp(c, d, tx);

    lerp(x1, x2, tz) * 2.0 - 1.0
}

pub(super) fn random_unit(x: i32, z: i32, seed: u32) -> f32 {
    let n = seed ^ (x as u32).wrapping_mul(0x9E37_79B9) ^ (z as u32).wrapping_mul(0x85EB_CA6B);
    hash_unit(n)
}

pub(super) fn random_unit_3d(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let n = seed
        ^ (x as u32).wrapping_mul(0x9E37_79B9)
        ^ (y as u32).wrapping_mul(0xC2B2_AE35)
        ^ (z as u32).wrapping_mul(0x85EB_CA6B);
    hash_unit(n)
}

pub(super) fn hash_bool(x: i32, y: i32, z: i32) -> bool {
    random_unit_3d(x, y, z, 0xB10B_5EED) > 0.5
}

fn hash_unit(mut n: u32) -> f32 {
    n ^= n >> 16;
    n = n.wrapping_mul(0x7FEB_352D);
    n ^= n >> 15;
    n = n.wrapping_mul(0x846C_A68B);
    n ^= n >> 16;
    n as f32 / u32::MAX as f32
}

fn smoothstep(value: f32) -> f32 {
    value * value * (3.0 - 2.0 * value)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
