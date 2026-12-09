"""Print the AOT cache namespace before the vLLM frontend or workers import vLLM."""
from zgcm_infer.kernels import resolve_scale_mode
from zgcm_infer.plugin import VALID_MXFP4_MODES, VALID_W8_BACKENDS, _get_env, isolate_compile_cache


def main():
    mode = _get_env("ZGCM_INFER_MXFP4_MODE", "ZGCM_MXFP4_MODE", "auto")
    w8 = _get_env("ZGCM_INFER_W8_BACKEND", "ZGCM_W8_BACKEND", "auto")
    if mode not in VALID_MXFP4_MODES or w8 not in VALID_W8_BACKENDS:
        raise ValueError(f"Unknown inference profile: {mode!r}, {w8!r}")
    print(isolate_compile_cache(mode, w8, resolve_scale_mode()))


if __name__ == "__main__":
    main()
