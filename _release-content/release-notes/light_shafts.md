---
title: Light Shafts in WebGL 2
authors: ["@openherd-lab"]
pull_requests: []
---

Add `LightShafts` to an HDR 3d camera, and rays of sunlight stream past whatever stands in front of the sun.

Until now, Bevy could only do this with `VolumetricFog`, which doesn't run in WebGL 2. `LightShafts` works on the finished picture instead: it takes the bright sky around the sun, smears it away from the sun at a low resolution, and adds it back before tonemapping. It needs no depth prepass and no shadow maps, and works with MSAA.

```rust
commands.spawn((
    Camera3d::default(),
    Hdr,
    LightShafts {
        direction_to_light: sun_transform.back().into(),
        ..default()
    },
));
```

In exchange, only a light in the view, or just outside it, makes shafts. See the `light_shafts` example.
