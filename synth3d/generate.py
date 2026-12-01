import blenderproc as bproc  # noqa: F401  (must be the first import)

import argparse
import colorsys
from pathlib import Path

import numpy as np

SHAPES = ["CUBE", "CYLINDER", "SPHERE", "CONE"]
PLAIN_COLOURS = [
    [0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.1, 0.3, 0.9], [0.9, 0.8, 0.1],
]
SIZE = 64
MAX_OBJECTS = 3
MIN_PIXELS = 20
CHUNK = 500


def random_colour(rng: np.random.Generator) -> list[float]:
    return list(colorsys.hsv_to_rgb(
        rng.uniform(), rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0)
    ))


def material(name: str, colour: list[float], flat: bool,
             rng: np.random.Generator):
    result = bproc.material.create(name)
    if flat:
        result.make_emissive(
            emission_strength=1.0, replace=True,
            emission_color=[*colour, 1.0],
        )
    else:
        result.set_principled_shader_value("Base Color", [*colour, 1.0])
        result.set_principled_shader_value(
            "Roughness", float(rng.uniform(0.2, 0.9))
        )
    return result


def create_pool() -> list[list]:
    pool = []
    for shape, name in enumerate(SHAPES):
        copies = []
        for _ in range(MAX_OBJECTS):
            obj = bproc.object.create_primitive(name)
            obj.set_cp("category_id", shape + 1)
            obj.hide(True)
            copies.append(obj)
        pool.append(copies)
    return pool


def place_objects(pool: list[list], rng: np.random.Generator, style: str
                  ) -> list:
    for copies in pool:
        for obj in copies:
            obj.hide(True)
    used = [0] * len(SHAPES)
    shown = []
    centres: list[np.ndarray] = []
    for _ in range(int(rng.integers(1, MAX_OBJECTS + 1))):
        for _ in range(30):
            centre = rng.uniform(-2.2, 2.2, size=2)
            if all(np.linalg.norm(centre - c) > 1.6 for c in centres):
                break
        else:
            continue
        shape = int(rng.integers(len(SHAPES)))
        obj = pool[shape][used[shape]]
        used[shape] += 1
        scale = float(rng.uniform(0.45, 0.8))
        obj.set_scale([scale] * 3)
        obj.set_location([*centre, scale])
        obj.set_rotation_euler([0, 0, float(rng.uniform(0, np.pi))])
        colour = (PLAIN_COLOURS[shape] if style == "plain"
                  else random_colour(rng))
        obj.replace_materials(
            material(f"m{len(shown)}", colour, style == "flat", rng)
        )
        obj.hide(False)
        shown.append(obj)
        centres.append(centre)
    return shown


def set_camera(rng: np.random.Generator, style: str) -> None:
    if style == "plain":
        azimuth, elevation, distance = np.pi / 4, np.radians(35), 8.0
    else:
        azimuth = rng.uniform(0, 2 * np.pi)
        elevation = np.radians(rng.uniform(15, 70))
        distance = rng.uniform(6.5, 9.5)
    location = distance * np.array([
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation),
    ])
    target = np.array([0.0, 0.0, 0.3])
    if style != "plain":
        target[:2] += rng.uniform(-0.5, 0.5, 2)
    rotation = bproc.camera.rotation_from_forward_vec(target - location)
    bproc.camera.add_camera_pose(
        bproc.math.build_transformation_mat(location, rotation)
    )


def set_light(light, rng: np.random.Generator, style: str) -> None:
    if style == "plain":
        light.set_location([4, -4, 6])
        light.set_energy(1000)
        light.set_color([1, 1, 1])
        return
    angle = rng.uniform(0, 2 * np.pi)
    light.set_location([
        5 * np.cos(angle), 5 * np.sin(angle), rng.uniform(3, 8)
    ])
    light.set_energy(float(rng.uniform(300, 1500)))
    light.set_color(list(colorsys.hsv_to_rgb(
        rng.uniform(0.05, 0.6), rng.uniform(0, 0.3), 1.0
    )))


def boxes_from_ids(segmap: np.ndarray, attributes: list[dict]
                   ) -> tuple[list[list[float]], list[int]]:
    boxes, classes = [], []
    for attribute in attributes:
        category = int(attribute["category_id"])
        if category < 1:
            continue
        rows, cols = np.nonzero(segmap == attribute["idx"])
        if len(rows) < MIN_PIXELS:
            continue
        boxes.append([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
        classes.append(category - 1)
    return boxes, classes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("style", choices=["plain", "flat", "random"])
    parser.add_argument("count", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    bproc.init()
    bproc.camera.set_resolution(SIZE, SIZE)
    bproc.renderer.set_max_amount_of_samples(16)
    floor = bproc.object.create_primitive("PLANE", scale=[20, 20, 1])
    floor.set_cp("category_id", 0)
    pool = create_pool()
    light = bproc.types.Light()
    bproc.renderer.enable_segmentation_output(
        map_by=["instance", "category_id"], default_values={"category_id": 0}
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for chunk, start in enumerate(range(0, args.count, CHUNK)):
        path = args.out.with_name(f"{args.out.stem}_part{chunk:03d}.npz")
        if path.exists():
            print(f"SKIP {path}")
            continue
        rng = np.random.default_rng([args.seed, chunk])
        count = min(CHUNK, args.count - start)
        render_chunk(count, args.style, rng, floor, light, pool, path)


def render_chunk(count: int, style: str, rng: np.random.Generator, floor,
                 light, pool: list[list], path: Path) -> None:
    images = np.zeros((count, SIZE, SIZE, 3), dtype=np.uint8)
    boxes = np.full((count, MAX_OBJECTS, 4), -1, dtype=np.int16)
    classes = np.full((count, MAX_OBJECTS), -1, dtype=np.int8)
    for index in range(count):
        flat = style == "flat"
        floor_colour = ([0.5, 0.5, 0.5] if style == "plain"
                        else random_colour(rng))
        floor.replace_materials(material("floor", floor_colour, flat, rng))
        bproc.renderer.set_world_background(
            [0.05, 0.05, 0.05] if style == "plain"
            else random_colour(rng),
            strength=0.3 if not flat else 1.0,
        )
        set_light(light, rng, style)
        place_objects(pool, rng, style)
        set_camera(rng, style)
        data = bproc.renderer.render()
        found_boxes, found_classes = boxes_from_ids(
            data["instance_segmaps"][0], data["instance_attribute_maps"][0]
        )
        images[index] = data["colors"][0]
        for slot, (box, cls) in enumerate(zip(found_boxes, found_classes)):
            boxes[index, slot] = box
            classes[index, slot] = cls
        bproc.utility.reset_keyframes()

    np.savez_compressed(path, images=images, boxes=boxes, classes=classes)
    print(f"SAVED {path} {count} images, {int((classes >= 0).sum())} objects")


if __name__ == "__main__":
    main()
