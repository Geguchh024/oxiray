# Oxiray

A small 3D engine in Rust and WebGPU, with its own ray tracer. It shows a textured, lit 3D
model on a lawn of 100,000 blades of grass that sway in the wind, or an island at night, lit by
a campfire that you can move around. The same Rust code runs as a desktop program and in the
browser (WebGPU only, there is no WebGL fallback).

- **Drag** with the left mouse button to rotate, **scroll** to zoom.
- Choose **Island at night** in the **Scene** menu, then drag the **campfire** with the mouse.
  All shadows are ray traced, so they follow it right away.
- The **Debug** overlay shows how fast it runs (explained below). Drag it by its title,
  or click the small arrow to fold it.

## Run it

You need [rustup](https://rustup.rs). It reads `rust-toolchain.toml` and installs the
right Rust version, including the browser target.

**Desktop**

```powershell
cargo run
```

**Browser**: install [Trunk](https://trunkrs.dev) once, start it, then open
<http://localhost:8080> in Chrome or Edge. It rebuilds whenever you save a file.

```powershell
cargo install trunk --version 0.22.3 --locked
```

```powershell
trunk serve
```

**Checks**

```powershell
cargo test
```

```powershell
cargo clippy --all-targets -- -D warnings
```

```powershell
cargo clippy --target wasm32-unknown-unknown -- -D warnings
```

Some tests run on the real GPU, so they need one.

### If something goes wrong

- *"can't find crate for `std`"* or a missing `wasm32-unknown-unknown` target: another
  Rust installation comes before rustup on your `PATH`. Put rustup first in this
  terminal, then try again:

  ```powershell
  $env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"
  ```

- *"WebGPU is not available"*: update the browser and turn on hardware acceleration.
  WebGPU also needs `https://` or `localhost`.
- Red *"Loader Message"* lines when the desktop program starts, for example about a
  missing `EOSOverlayVkLayer-Win64.json`: these come from other programs, such as game
  launchers, that registered a Vulkan add-on and didn't clean up. They are harmless.
- A very low FPS just after returning to a hidden browser tab: hidden pages don't draw,
  and that pause counts as one long frame. It corrects itself within a second.
- To try another desktop backend, set it before `cargo run`:

  ```powershell
  $env:WGPU_BACKEND = "dx12"
  ```

## Reading the overlay

| Row | Meaning |
| --- | --- |
| FPS, Frame time | From one frame to the next, *including* waiting for the screen |
| GPU culling | How long the GPU took to find the blades of grass that are in view |
| GPU shadows | How long the GPU took to draw the shadow map. 0 if the shadows come from rays |
| GPU prepass | How long the GPU took to find the depth and direction of each pixel. 0 unless a view needs it |
| GPU scene | How long the GPU worked on the model, grass, soil and anti-aliasing |
| GPU rays | How long the GPU traced rays. 0 while nothing needs them |
| GPU overlay | How long the GPU worked on the overlay itself |
| Blades drawn | How many blades were left after culling and thinning out. All of them in the ray traced view |

The **Scene** menu switches between the lawn in the sun and the island at night.

The **View** menu decides what you see:

- **Normal**: the scene, drawn triangle by triangle.
- **Ray traced**: what the ray tracer sees. It looks almost the same, but all shadows are exact,
  as if the sun was a tiny point. This is slow, and meant for checking the normal view.
- **Depth**: how far away everything is. White is right in front of the camera, and it gets
  half as bright for every meter. The sky is black.
- **Surface directions**: which way everything faces. More red means towards x, more green
  up, and more blue towards z. So the soil is green.

The **Shadows** menu is for the normal view:

- **Shadow map**: fast, with soft edges, but thin shadows get blurred or lost. Not possible on
  the island.
- **Rays, half resolution**: one ray for every 2x2 pixels finds out whether the sun can be seen
  from there. The rays of several frames are averaged, which makes the shadows sharp where they
  touch what casts them, and softer farther away. While you turn the camera they get a little
  blurry.
- **Rays, full resolution**: one ray for each pixel. More than twice as slow, and hardly better
  unless something moves.

To see how much room is left, compare the GPU rows with the time one frame may take:
6.9 ms on a 144 Hz screen, 16.7 ms at 60 Hz. When they get close to it, the FPS drops.

- Don't compare small numbers too strictly. A GPU with little to do runs slower to save
  power, so the same work takes longer.
- Chrome rounds each measurement for privacy. The overlay shows the average of half a
  second, which hides most of that.
- *"not available"* means that this GPU or browser can't measure time.

## How a frame is drawn

**Once, at the start**

1. `app.rs` opens the window (in the browser: takes over the `<canvas>`).
2. `gpu.rs` connects to the GPU. This is async, because a browser page may never block.
   The result comes back to the event loop as a message.
3. `assets.rs` loads the `.glb`: triangles, materials, images, and where each mesh is
   placed. `camera.rs` then moves the camera so that the whole model is visible. `bvh.rs`
   builds a tree of boxes from the triangles, for tracing rays.
4. `renderer.rs` copies it all to the GPU, and `texture.rs` makes the mipmaps (smaller
   copies of each texture, for when the model is far away).

The grass doesn't wait for the model: `grass.rs` picks a random place, size and color
for every blade and sends that list to the GPU once. It never changes after that.

**Then for every frame**

1. `app.rs` gets `RedrawRequested` and asks `gpu.rs` for the next image of the window.
   This waits for the screen (vsync). If the window has size 0, drawing stops until it
   is resized.
2. `renderer.rs` sends the camera, the light and the time to the GPU.
3. `grass_culling.rs` records the **culling pass**. Its compute shader checks every blade
   and copies those that may be in view, or whose shadow may be, to one of two lists,
   near or distant, and counts them. Far
   away it leaves out up to 40% of the blades and makes the others wider (LOD, "level of
   detail").
4. `shadow.rs` records the **shadow pass**. It draws the model and the grass into the
   shadow map. Each pixel of the map belongs to one spot on the ground, and stores how far
   the sunlight gets on its way there. The blades move, so this happens every frame.
   With shadows from rays, two other passes replace this one, see below.
5. `renderer.rs` records the **scene pass**:
   - The color image is cleared to blue, and the depth buffer to "infinitely far". Both
     have 4 samples per pixel, for anti-aliasing.
   - Each mesh is drawn with one *instanced* draw call: one copy of the mesh, plus a
     buffer with one matrix per place where it appears.
   - In `mesh.wgsl`, the vertex shader moves each corner to its place on the screen.
     The depth buffer keeps only the nearest surface of every pixel.
   - The fragment shader reads the five texture maps and works out the light with the
     GGX formulas in `pbr.wgsl`: sun + ambient light + glow.
   - The grass is two *indirect* draw calls, one per list: the GPU reads the number of
     blades from the result of the culling pass. `grass.wgsl` builds the 7 corners of
     each blade (5 for distant ones) and bends it with the wind.
   - The soil comes last, because the grass hides most of it. `ground.wgsl` draws
     the flat square, and `soil.wgsl` calculates its look from noise, without textures.
   - Model, grass and soil ask the shadow map how much sun reaches each pixel (`sunlight` in
     `frame.wgsl`). A pixel that is farther from the sun than the map says is in shadow.
     The light from the sky gets weaker towards the roots, which is only an estimate.
   - At the end of the pass, the 4 samples of each pixel are averaged into the window
     image.
6. `ui.rs` records the **overlay pass**, which draws egui on top without clearing.
7. `gpu_timer.rs` asks for the times the GPU wrote down at the start and end of each
   pass. They arrive a few frames later, so nothing has to wait.
8. The image is shown, and the next frame is requested.

With **shadows from rays**, these passes replace step 4:

- `prepass.rs` records the **prepass**. It draws the scene without light, and stores only the
  depth, which way the surface faces, how far it has moved since the previous frame, and whether
  it is grass, soil or a mesh.
- `sun_rays.rs` records the **ray pass**. Its first shaders bend the blades and fit the tree of
  boxes to them, as in the ray traced view below. Then `sun_rays.wgsl` calculates where the
  surface in a pixel is, and sends a ray from there to a random spot on the sun. `trace.wgsl`
  stops at the first thing in the way. It doesn't matter what that is, or whether something else
  is closer.
- The last shader of the ray pass is `sun_average.wgsl`. For each pixel, it finds out where its
  surface was in the previous frame, takes the average from there, and adds the new ray.
- In the scene pass, model, grass and soil read the result (`sunlight.wgsl`) instead of asking
  the shadow map.

The views **Depth** and **Surface directions** replace steps 4 and 5. They need the prepass as
well, and `debug_view.rs` shows what it has stored.

In the **ray traced** view, `ray_tracer.rs` replaces steps 3 to 5:

- A compute shader (`ray_tracer.wgsl`) sends one ray from the camera through the middle of
  each pixel. `trace.wgsl` finds the closest triangle it hits, with the help of the tree of
  boxes.
- Before that, `bent_grass.wgsl` works out how the wind bends each of the 100,000 blades right
  now. The rays find them with a tree of boxes as well, and the same shader fits its boxes to
  the bent blades, from the innermost to the outermost. `blade.wgsl` knows the shape, the wind
  and the look of a blade, for the normal view too.
- The soil needs no triangles or boxes. It is flat and at height 0, so one division tells
  where a ray reaches it. Whatever is closer, the model or the soil, is what the pixel shows.
- Where a ray hits the model, the shader looks up the material and the textures.
  `lighting.wgsl` works out the light, and `soil.wgsl` does it for the soil. The normal view
  uses the same two files.
- A second ray goes from there towards the sun. If anything is in its way, the place is in
  shadow.
- That leaves jagged edges. So a second step makes a list of all pixels that look clearly
  different from a neighbor, and a third one sends four rays through each of them and takes
  the average. These rays only test the blades that the pixels around them have seen.
- Compute shaders can't write to the window. So the colors go into an image, which
  `show_image.wgsl` copies to the window.

### The island at night

The island goes through the same passes as the lawn, always with shadows from rays. What differs:

- Nothing is loaded from a file. `shapes.rs` makes the triangles of the palms and the campfire.
  The shape of the island and the sea is a formula, which `island.rs` and `island.wgsl` share.
- `campfire.rs` finds out whether the mouse is on the fire: it sends a ray from the camera
  through the mouse. While you drag, the fire goes where that ray reaches the ground, but never
  into the sea.
- When the fire moves, `renderer.rs` only sends a few new matrices and the new place of the
  light. The trees of boxes stay the same.
- `light_at` in `frame.wgsl` tells every shader where the light is and how strong. For the sun,
  that is the same everywhere. The light of the fire gets weaker with the distance.
- The shadow rays go to a random spot in a glowing ball in the flames, and stop there: what is
  behind the fire can't cast a shadow.
- The sky is drawn after everything else, only where nothing hides it. The flames come last.

### Choices that aren't obvious

- **Colors.** Light is calculated in linear numbers, but screens expect sRGB. The scene
  is drawn through an sRGB *view* of the window image, so the GPU converts it. egui
  converts by itself and uses a plain view of the same image. Color textures are stored
  as sRGB; roughness, metallic and normal maps are plain numbers.
- **Reversed depth.** 1 is near and 0 is infinitely far. With floating-point depth this
  stays precise at a distance, which will matter for big scenes.
- **A prepass with one sample.** The scene has 4 samples per pixel, but averaging their depth
  would be wrong at every edge: halfway between a blade and the soil is nothing. Also, the
  scene is lit while it is drawn. Shadow rays have to be finished by then, so they can't wait
  for the depth of the scene itself. Drawing everything twice sounds slow, but without light it
  takes only about 1.1 ms on a Radeon 780M at 1920 x 1080. The scene takes 5 to 6 ms.
- **One ray is enough.** It only says yes or no, but the average of many rays to different spots
  on the sun is a soft shadow. At half resolution, the 4 pixels of a square take turns, so after
  4 frames each one has had its own ray. Until then it borrows from its neighbors, which count
  much less. The sun has its real size (`SUN_RADIUS` in `renderer.rs`), so the soft edges are
  only about 1 mm wide for grass.
- **Averages that follow.** Old light is only useful for the same spot on the same surface. The
  soil and the model stand still, so only the camera matters. For grass, the prepass bends each
  blade twice: for now, and for the previous frame. If the depth there is a different one, the
  spot was hidden, and the average starts again.
- **Forgetting on purpose.** Shadows move over surfaces that don't, and there is no way to follow
  them. So the average never counts for more than 8 rays, and old light fades quickly. Between
  two pixels it counts even less: mixing them blurs a little, which would add up.
- **Each surface picks its pixel.** At an edge, a pixel shows several surfaces, but the average
  is only about the one in the middle. If the others used it as well, there would be bright and
  dark dots along all blades. So the scene pass compares the depth, and looks at the pixels
  around it if it doesn't fit.
- **Blades don't shade themselves.** A ray that starts on a blade would often hit that same
  blade, because of rounding errors, or because distant blades have a simpler shape than those
  in the tree. So when a ray hits a blade, `is_on_blade` checks whether it started there. That
  is rare, so it costs little.
- **Positions from depth.** The prepass doesn't store where things are. The place of a pixel and
  its depth are enough to calculate it (`surface.wgsl`), and reading less memory is faster.
- **Wind without memory.** The shader works out each blade from the time alone. Gusts are
  a map of smooth random values that slides over the lawn. A blade is part of a circle,
  so bending it never makes it longer.
- **A stretched shadow map.** Blades are a few mm wide, so the map needs tiny pixels, but
  a big map is slow. The camera circles the middle of the lawn. So the pixels are small
  there (under 1 mm), and larger towards the edges, which are always far away. The innermost
  25 cm, with the model and its shadow, are enlarged evenly: only the corners of a triangle
  get stretched, so uneven stretching would bend long triangles.
- **Soft shadow edges.** Every pixel looks at 9 places on the shadow map and takes the
  average. Far away these are farther apart, or thin shadows would flicker.
- **No false shadows.** A pixel of the map stores one height for a small area, so a surface
  could seem to be below itself, which looks like stripes. Grass and soil avoid that by
  moving each place a few mm towards the sun before comparing. The model moves it out of
  the surface instead, further where it is steeper. That keeps more of the small shadows.
- **Culling with balls.** A blade never gets longer, so it always stays inside a ball
  around its root. If that ball is outside the view, so is the blade, whatever the wind
  does. The ball is made large enough to contain the shadow as well.
- **Thinning out without popping.** Every blade has a fixed random number, and far away only
  those with a low number are drawn. A blade gets thinner before it is left out, and the
  others get as much wider as needed to cover the ground equally.
- **Neighbors are drawn together.** The list of blades goes through the lawn in squares of
  about 6 cm. A GPU keeps the part of the image and of the shadow map it last worked on in
  a small, fast cache, so jumping around randomly is slow. On an integrated AMD GPU
  (Radeon 780M, 1920 x 1080) this order cut the time for the scene from 6.5 to 3.2 ms.
- **A tree of boxes (BVH).** The ray tracer has to find what a ray hits. The mesh is
  in a box, which contains two smaller boxes, and so on down to a few triangles. Whatever
  is in a box that the ray misses can be skipped. So a ray tests about 25 boxes and 3
  triangles of the bottle instead of all 4510. The boxes are cut where the smallest
  boxes with the fewest triangles result, not simply in the middle.
- **One tree for moving grass.** `grass_tree.rs` builds a tree around the blades. They move all
  the time, but building it takes about 0.2 s, far too long for every frame. So it is decided
  only once which blades share a box, for a normal wind. The blades stay on their roots, so
  neighbors stay neighbors. In every frame, the GPU only makes each box as small as possible.
  That takes less than 1 ms, but saves 5 to 9 ms compared with boxes large enough for any wind.
- **Moving the ray, not the mesh.** Each mesh has one tree, however often it appears. For
  each copy, the ray is moved into the space of the mesh, which takes two multiplications
  with a matrix.
- **Textures in layers.** A ray can hit any material, so the shader needs all textures at
  once. WebGPU has no lists of textures, but a texture can have layers of the same size. So
  there is one for colors and one for data, and smaller images are enlarged to fit.
- **Rays start outside.** The model is made of flat triangles, but lit as if it was round.
  Where the sun only grazes it, whole triangles would be in the shadow of their neighbors.
  So the ray to the sun starts on the round surface, which `trace.wgsl` estimates.
- **Extra rays only at edges.** Without grass, less than 2% of the pixels are next to an edge.
  In the grass, almost all of them are.
- **Reusing what is known.** So with grass, the extra rays took 80% of the time. But what is on
  both sides of an edge is already known: the blades that the pixels around it have seen. Now
  the extra rays only test those (at most 9), and the soil and the model. On a Radeon 780M, an
  image took 65 instead of 250 ms, and looks almost the same.
- **Three flat pieces.** A ray doesn't test the 5 triangles of a blade. All pieces of a blade
  contain the direction of its flat side. Seen along it they are just three lines, and finding
  out where a ray crosses a line is easy.
- **A list of edges.** A GPU works on 64 pixels together, and waits for the slowest one. If
  just a few of them need more rays, the others do nothing. With all edges in one list, every
  place is used.
- **A small stack.** While a ray goes through the tree, the shader remembers which boxes it
  still has to look at. It stores only their numbers. With the distances it was more than the
  fast memory of an AMD Radeon 780M can hold, and the desktop version took two to four times
  as long.
- **No stack for shadow rays.** A ray to the sun can stop at the first thing it hits, so the
  order of the boxes doesn't matter. Then it needs no list at all: each box knows which one comes
  after it (`Node::next` in `bvh.rs`). On a Radeon 780M that made the ray pass 30 to 40%
  faster, with exactly the same shadows.
- **No shadow map for the fire.** A shadow map is a picture of the scene as the light sees it.
  The sun shines from one side, so one picture is enough. A fire shines in all directions, so it
  would need six of them. Rays don't care: they just start in another direction.
- **More rays for the fire.** The light is larger and closer than the sun, so the soft edges of
  its shadows are wide, and need more rays to look smooth. The average counts up to 20 of them.
  While you move the fire it is only 3, or the old shadows would leave a trail. So there is a
  little noise until you stop.
- **Only the brightness flickers.** If the light itself jumped around, all shadows would have to
  start again in every frame.
- **Flames without triangles.** Fire is glowing gas. So the shader walks through it in 28 steps
  and adds up the glow, which comes from noise that moves upwards (`flame.wgsl`). It stops at the
  depth that the prepass has found. That is why the logs in front hide the flames correctly.
- **Bright colors at night.** Close to the fire, the light is much brighter than a screen can
  show. `to_screen` in `frame.wgsl` squeezes it, so bright places don't just turn into flat
  yellow.
- **Fading detail.** Detail smaller than a pixel flickers. So the soil fades it to its
  average, and distant blades are lit more like one surface.

### Shadow map or rays?

GPU times in milliseconds at 1920 x 1080, for the view at the start. "Total" is the sum of all
passes, including culling and the overlay.

| GPU | Shadows | Shadow map | Prepass | Rays | Scene | Total |
|---|---|---|---|---|---|---|
| Radeon 780M, desktop | Shadow map | 0.15 | - | - | 5.1 | **5.3** |
| | Rays, half resolution | - | 1.1 | 4.1 | 5.8 | **11.0** |
| | Rays, full resolution | - | 1.1 | 9.5 | 5.6 | **16.2** |
| Radeon 780M, Chrome | Shadow map | 0.15 | - | - | 3.2 | **3.4** |
| | Rays, half resolution | - | 1.1 | 4.6 | 3.9 | **9.6** |
| | Rays, full resolution | - | 1.1 | 9.0 | 3.9 | **14.0** |
| RTX 5060 Laptop, desktop | Shadow map | 0.07 | - | - | 0.6 | **0.7** |
| | Rays, half resolution | - | 0.2 | 1.4 | 0.6 | **2.2** |
| | Rays, full resolution | - | 0.2 | 3.7 | 0.6 | **4.5** |

The desktop version used Vulkan. Chrome needs about 2 ms more per frame for itself: it got 144
FPS (the limit of the screen), 89 and 62 on the Radeon.

The distance matters as well. These are the totals for the desktop version on the Radeon 780M:

| Shadows | Close | Start | Far away |
|---|---|---|---|
| Shadow map | 4.3 | 5.3 | 5.5 |
| Rays, half resolution | 8.1 | 11.0 | 11.1 |
| Rays, full resolution | 11.2 | 16.2 | 17.5 |

60 FPS leave 16.7 ms per frame. So on the Radeon 780M, half resolution stays well below that at
every distance. Full resolution just makes it at the start, and is slightly too slow far away.

- The **shadow map** is by far the fastest, and never noisy. But thin shadows of blades get
  lost or blurry, and the edges are not as soft or sharp as they would really be.
- **Rays** show the shadow of every blade, sharp where it touches the ground and softer farther
  away. The price is a little noise and blur where shadows move quickly.
- **Half resolution** looks almost the same as full resolution, for about half the time in the
  ray pass. It has a quarter of the rays, so moving shadows are a little noisier.

The **island at night** is always drawn with rays. These are the times for the view at the start,
with the desktop version:

| GPU | Shadows | Prepass | Rays | Scene | Total |
|---|---|---|---|---|---|
| Radeon 780M | Rays, half resolution | 0.5 | 2.7 | 5.6 | **8.8** |
| | Rays, full resolution | 0.5 | 6.6 | 5.6 | **12.7** |
| RTX 5060 Laptop | Rays, half resolution | 0.1 | 1.1 | 1.1 | **2.3** |

Close to the grass, with the flames right in front of the camera, the Radeon needs about 15 ms at
half resolution.

## Files

| File | Job |
| --- | --- |
| `src/main.rs` | Entry point |
| `src/app.rs` | Window, mouse, and when to draw |
| `src/gpu.rs` | GPU connection and window images |
| `src/camera.rs` | Orbit camera |
| `src/assets.rs` | Reads `.glb` files |
| `src/model.rs` | The loaded model, before it is on the GPU |
| `src/bvh.rs` | Sorts triangles, or anything else, into a tree of boxes, for tracing rays |
| `src/grass_tree.rs` | Sorts the blades into a tree of boxes |
| `src/bent_grass.rs`, `bent_grass.wgsl` | Bends the blades for all rays and fits the boxes to them, once per frame |
| `src/ray_scene.rs`, `trace.wgsl` | Everything a ray can hit, and finding out what it hits |
| `src/ray_tracer.rs`, `ray_tracer.wgsl`, `show_image.wgsl` | Draws the scene by tracing rays |
| `src/sun_rays.rs`, `sun_rays.wgsl`, `sun_average.wgsl`, `sunlight.wgsl` | Ray traced shadows for the normal view |
| `src/texture.rs`, `mipmap.wgsl` | Texture upload and mipmaps |
| `src/renderer.rs`, `mesh.wgsl` | Draws the frame, and the model in it |
| `src/grass.rs`, `grass.wgsl` | The blades, and how the normal view draws them |
| `src/grass_culling.rs`, `grass_culling.wgsl` | Finds the blades in view, and simplifies distant ones |
| `src/ground.rs`, `ground.wgsl` | The soil |
| `src/island.rs`, `island_ground.wgsl`, `sky.wgsl`, `fire.wgsl` | The island: what stands on it, and how the normal view draws the ground, the sea, the sky and the fire |
| `src/shapes.rs` | Makes the palms and the campfire out of triangles |
| `src/campfire.rs` | Where the campfire is, its light, and dragging it |
| `src/shadow.rs`, `shadow.wgsl` | Draws the shadow map |
| `src/prepass.rs`, `surface.wgsl` | Finds the depth, direction, movement and kind of surface in each pixel |
| `src/debug_view.rs`, `debug_view.wgsl` | Shows what the prepass has found |
| `src/pipeline.rs` | Settings shared by everything in the scene |
| `src/blade.wgsl`, `flame.wgsl`, `frame.wgsl`, `island.wgsl`, `lighting.wgsl`, `night_sky.wgsl`, `noise.wgsl`, `pbr.wgsl`, `soil.wgsl` | Shader code used by several shaders |
| `src/gpu_timer.rs` | Measures the GPU |
| `src/readback.rs` | Brings results from the GPU to the CPU without waiting |
| `src/ui.rs` | Debug overlay |
| `src/platform.rs` | Everything that differs between desktop and browser |
| `src/pbr_test.wgsl`, `grass_test.wgsl` | Test the lighting and the wind on the GPU |

To show another model, put a `.glb` file in `assets/` and change `MODEL_PATH` in
`src/app.rs`. To change the weather, edit the `WIND_` values in `src/blade.wgsl`. If you change
the direction, `src/grass_tree.rs` needs the new one too, for the tests and for a good tree.

## Known limits

- No transparency, animation or skinning yet.
- Shadows only block the sun or the campfire. The light from the sky doesn't know about them, so
  shadows on metal are faint: except for highlights, metal mostly shows its surroundings.
- With the shadow map, shadows of details smaller than about 3 mm get lost.
- On the island, the sea only mirrors the sky and the light of the fire, not the palms or the
  flames. The moon is just a picture and casts no shadows.
- The flames don't bend around anything, so they can reach into the leaves of a palm. The grass
  doesn't burn either.
- Leaves are lit from one side only. No light shines through them.
- The shadow map assumes flat ground at height 0, and that the camera circles the middle of
  the lawn. A larger model would need a larger `MIDDLE` in `src/frame.wgsl`.
- In the ray traced view, distant grass is not simplified.
  Things thinner than a pixel can get gaps, because the first rays may miss them.
- Rays are slow, see "Shadow map or rays?". An image of the ray traced view takes about 80 ms on
  a Radeon 780M at 1920 x 1080.
- The ray tracer shows nothing until the model is loaded. It tries the copies of a mesh one by
  one, which would be slow with thousands of them.
- Culling only skips blades outside the view, not those hidden behind others. Many thin
  blades with anti-aliasing still take part of the GPU time.
- The distances for simpler grass are in meters. They don't adapt to the window size.
- Blades pass through the model, and the lawn ends after 4 by 4 meters.
- The grass jumps once an hour, when its clock starts over to stay precise.
- Images must be PNG or JPEG inside the `.glb`. Textures always repeat, and only the
  first set of texture coordinates is used.
- Normal maps need tangents in the file. Mirrored meshes look inside out. Both give a
  warning in the log.
- Ambient light is a rough approximation, so metals look a bit dark away from the sun.
- Browsers hide the exact GPU model, so the overlay shows only its maker and family.

## License

The code is under the [MIT license](LICENSE). The model is public domain (CC0), see
[assets/LICENSES.md](assets/LICENSES.md).
