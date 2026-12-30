//! Light shafts: the bright part of the picture around a distant light, smeared away from it.
//!
//! 1. `mask` keeps what's brighter than the threshold and near the light, at a low resolution.
//! 2. `blur_fine`, then `blur_coarse`, average it along the line from each pixel to the light.
//!    Together they take SAMPLES * SAMPLES evenly spaced samples for the price of 2 * SAMPLES.
//! 3. `composite` tints the result, and the pipeline adds it to the picture.
//!
//! It needs no depth, so it works with MSAA and in WebGL 2. The idea is from "Volumetric Light
//! Scattering as a Post-Process", GPU Gems 3, chapter 13.

struct LightShaftsUniforms {
    // The part of the source texture this view covers: origin and size, in UV.
    viewport: vec4<f32>,
    // Linear RGB, already multiplied by the intensity and the fade.
    color: vec4<f32>,
    // Where the light is, in the view's UV. It can be outside 0..1.
    light: vec2<f32>,
    aspect: f32,
    threshold: f32,
    max_brightness: f32,
    source_radius: f32,
    length: f32,
    // Keeps the size a multiple of 16 bytes, for WebGL 2.
    padding: f32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> uniforms: LightShaftsUniforms;

const SAMPLES: i32 = 12;

// How far `uv` is from the light, in heights of the view.
fn distance_to_light(uv: vec2<f32>) -> f32 {
    return length((uv - uniforms.light) * vec2<f32>(uniforms.aspect, 1.0));
}

fn bright_part(uv: vec2<f32>) -> vec3<f32> {
    let color = max(textureSampleLevel(input_texture, input_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    let brightness = max(color.r, max(color.g, color.b));
    // The cap comes before averaging, so one very bright pixel can't flicker.
    let wanted = clamp(brightness - uniforms.threshold, 0.0, uniforms.max_brightness);
    return color * (wanted / max(brightness, 1e-4));
}

@fragment
fn mask(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let near = 1.0 - smoothstep(0.0, uniforms.source_radius, distance_to_light(uv));
    let center = uniforms.viewport.xy + uv * uniforms.viewport.zw;
    // Four bilinear taps cover the pixels that one low-resolution pixel stands for.
    let step = 0.25 * vec2<f32>(dpdx(center.x), dpdy(center.y));
    let low = uniforms.viewport.xy;
    let high = low + uniforms.viewport.zw;
    var color = bright_part(clamp(center + step, low, high));
    color += bright_part(clamp(center - step, low, high));
    color += bright_part(clamp(center + vec2<f32>(step.x, -step.y), low, high));
    color += bright_part(clamp(center + vec2<f32>(-step.x, step.y), low, high));
    return vec4<f32>(color * 0.25 * near, 1.0);
}

// Averages SAMPLES samples from `uv` towards the light, `stride` of the whole way apart.
fn blur(uv: vec2<f32>, stride: f32) -> vec4<f32> {
    let step = (uniforms.light - uv) * stride;
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < SAMPLES; i++) {
        let at = uv + step * f32(i);
        // Nothing is known outside the view, so no light comes from there.
        let inside = all(at >= vec2<f32>(0.0)) && all(at <= vec2<f32>(1.0));
        sum += textureSampleLevel(input_texture, input_sampler, at, 0.0).rgb * f32(inside);
    }
    return vec4<f32>(sum / f32(SAMPLES), 1.0);
}

@fragment
fn blur_fine(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return blur(uv, uniforms.length / f32(SAMPLES * SAMPLES));
}

@fragment
fn blur_coarse(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return blur(uv, uniforms.length / f32(SAMPLES));
}

@fragment
fn composite(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let shafts = textureSampleLevel(input_texture, input_sampler, uv, 0.0).rgb;
    return vec4<f32>(shafts * uniforms.color.rgb, 0.0);
}
