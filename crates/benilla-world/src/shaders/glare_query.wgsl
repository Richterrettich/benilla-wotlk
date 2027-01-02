// One point of a glare body's disc, drawn inside an occlusion query at the far plane, reverse-Z 0.0:
// it passes where nothing of the world has written depth. It writes no colour (`sun/measure.rs`).

@vertex
fn vertex(@location(0) ndc: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(ndc, 0.0, 1.0);
}

@fragment
fn fragment() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
