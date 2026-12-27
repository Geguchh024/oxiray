// Draws the flames and sparks of the campfire. flame.wgsl, frame.wgsl, noise.wgsl,
// surface.wgsl and sunlight.wgsl are added to the end when it is compiled.

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) world_position: vec3f,
    // From -1 to 1 across the square.
    @location(1) place: vec2f,
    // How bright a spark is. Negative for the flames.
    @location(2) spark: f32,
}

// Squares that face the camera. The first one is for the flames, and the others are sparks.
@vertex
fn vs_main(
    @builtin(vertex_index) corner: u32,
    @builtin(instance_index) number: u32,
) -> VertexOutput {
    var middle = frame.fire.xyz + vec3f(0.0, 0.1, 0.0);
    var size = 0.8;
    var spark = -1.0;
    if number > 0 {
        // Each spark starts again and again, and flies a different way every time.
        let life = frame.time / 1.8 + random(vec2i(i32(number), 1));
        let age = fract(life);
        let flight = vec2i(i32(number), i32(floor(life)) % 1000);
        let angle = random(flight + 10) * 6.283 + age * 3.0 * (random(flight + 20) - 0.5);
        let away = 0.04 + age * 0.3 * random(flight + 30);
        let ground = frame.fire.xyz - vec3f(0.0, LIGHT_HEIGHT, 0.0);
        let up = 0.1 + (0.4 + 0.8 * random(flight + 40)) * age;
        middle = ground + vec3f(cos(angle) * away, up, sin(angle) * away);
        size = 0.0035 * (1.0 - 0.6 * age);
        spark = (1.0 - age) * (1.0 - age);
    }

    let forward = normalize(middle - frame.camera_position.xyz);
    let right = normalize(cross(forward, vec3f(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    var out: VertexOutput;
    out.place = vec2f(f32(corner & 1), f32(corner >> 1)) * 2.0 - 1.0;
    out.world_position = middle + (right * out.place.x + up * out.place.y) * size;
    out.clip_position = frame.view_projection * vec4f(out.world_position, 1.0);
    if number == 0 {
        // The flames are not flat, so what is in front of them is found out below. Here, move the
        // square in front of everything.
        out.clip_position.z = out.clip_position.w;
    }
    out.spark = spark;
    return out;
}

// This is added to what is already there, because flames shine but hide nothing.
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    if in.spark >= 0.0 {
        let round = saturate(1.0 - dot(in.place, in.place));
        return vec4f(vec3f(1.0, 0.5, 0.14) * in.spark * round, 0.0);
    }
    let origin = frame.camera_position.xyz;
    let direction = normalize(in.world_position - origin);
    // How far can we see here? sun_average.wgsl has stored the depth of each pixel.
    let pixel = vec2u(in.clip_position.xy);
    let depth = textureLoad(average_image, pixel, 0).y;
    var limit = 1e30;
    if depth > 0.0 {
        let size = textureDimensions(average_image);
        limit = distance(origin, position_from_depth(pixel, size, depth));
    }
    return vec4f(flame(origin, direction, limit), 0.0);
}
