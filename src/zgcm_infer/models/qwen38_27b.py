from zgcm_infer.models.base import ModelProfile


QWEN38_27B_PROFILE = ModelProfile(
    name="qwen38_27b",
    family="qwen3_5",
    num_layers=64,
    hidden_size=5120,
    aliases=("zgcm15", "zgcm-1.5", "qwen3.8-27b", "qwen3_5_27b"),
)
