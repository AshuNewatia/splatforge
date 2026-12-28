"""TRELLIS.2 baseline (image -> GLB mesh). Run inside TRELLIS.2's own environment (Linux, 24 GB+).

    PYTHONPATH=third_party/TRELLIS.2:. python -m reconstruction.baseline_trellis2 photo.png out.glb
"""
import argparse
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("out")
    a = p.parse_args()

    import o_voxel
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipe.cuda()
    start = time.perf_counter()
    mesh = pipe.run(Image.open(a.image))[0]
    print(f"generated in {time.perf_counter() - start:.1f} s")
    mesh.simplify(16777216)  # nvdiffrast limit
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=1_000_000,
        texture_size=4096, remesh=True, remesh_band=1, remesh_project=0, verbose=False)
    glb.export(a.out, extension_webp=True)


if __name__ == "__main__":
    main()
