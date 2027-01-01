//! Light shafts: the bright part of the picture around a distant light, smeared away from it.
//!
//! 1. `mask` keeps what's brighter than the threshold and near the light, at a low resolution.
//! 2. `blur_fine`, then `blur_coarse`, average it along the line from each pixel to the light.
//!    Together they take SAMPLES * SAMPLES different samples for the price of 2 * SAMPLES.
//! 3. `composite` tints the result and adds it to the picture, most where that is dark.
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
    // 1 if the picture's alpha says how much of the shafts a pixel gets, else 0.
    share_in_alpha: f32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> uniforms: LightShaftsUniforms;
@group(0) @binding(3) var picture: texture_2d<f32>;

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

// Averages SAMPLES samples from `uv` towards the light. Each is `ratio` times as far from the light
// as the one before, so that the fine pass exactly fills the gaps of the coarse one everywhere. The
// samples get denser near the light; the weights make up for that.
fn blur(uv: vec2<f32>, ratio: f32) -> vec4<f32> {
    let from_light = uv - uniforms.light;
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    var weight = 1.0;
    for (var i = 0; i < SAMPLES; i++) {
        let at = uniforms.light + from_light * weight;
        // Nothing is known outside the view, so no light comes from there.
        let inside = all(at >= vec2<f32>(0.0)) && all(at <= vec2<f32>(1.0));
        sum += textureSampleLevel(input_texture, input_sampler, at, 0.0).rgb * (weight * f32(inside));
        total += weight;
        weight *= ratio;
    }
    return vec4<f32>(sum / total, 1.0);
}

@fragment
fn blur_fine(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return blur(uv, pow(1.0 - uniforms.length, 1.0 / f32(SAMPLES * SAMPLES)));
}

@fragment
fn blur_coarse(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return blur(uv, pow(1.0 - uniforms.length, 1.0 / f32(SAMPLES)));
}

@fragment
fn composite(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let color = textureSampleLevel(picture, input_sampler, uv, 0.0);
    // This draws over the whole target, because what's outside the view has to be carried over too.
    let in_view = (uv - uniforms.viewport.xy) / uniforms.viewport.zw;
    let inside = all(in_view >= vec2<f32>(0.0)) && all(in_view <= vec2<f32>(1.0));
    let shafts = textureSampleLevel(input_texture, input_sampler, in_view, 0.0).rgb;
    // As in a "screen" blend, what's bright already gets less, or the sky would wash out.
    let room = 1.0 - clamp(max(color.r, max(color.g, color.b)), 0.0, 1.0);
    return vec4<f32>(color.rgb + shafts * uniforms.color.rgb * (room * f32(inside) * mix(1.0, saturate(color.a), uniforms.share_in_alpha)),
        mix(color.a, 1.0, uniforms.share_in_alpha));
}
