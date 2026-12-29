import taichi as ti

def initialize_backend(device="metal", precision="float32"):

    devices = {
        "metal": ti.metal,
        "cuda": ti.cuda,
        "cpu": ti.cpu
    }

    precisions = {
        "float32": ti.f32,
        "float64": ti.f64
    }

    if device == "metal" and precision == "float64":
        raise ValueError("Uncapable to perform float64 precission on Apple GPU")

    dtype = precisions[precision]

    ti.init(
        arch=devices[device],
        default_fp=dtype,
        enable_fallback=False
    )

    return dtype