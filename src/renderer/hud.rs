use super::PlaceBlock;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct HudVertex {
    position: [f32; 2],
    color: [f32; 4],
}

impl HudVertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4];

    pub(super) fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<HudVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

pub(super) fn build_hud_vertices(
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
