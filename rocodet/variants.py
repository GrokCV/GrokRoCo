"""Experiment names shared by training, prediction and evaluation."""

BASELINES = (
    "rtdetrv2",
    "yolov5s",
    "yolov8s",
    "faster_rcnn",
    "cascade_rcnn",
    "fcos",
    "deformable_detr",
    "retinanet",
    "yolox_s",
    "yolov10_s",
    "yolov9_s",
)

COMPONENTS = ("spm", "oqc", "rcqi", "tmr")
ABLATIONS = {
    "tmr-only": ("tmr",),
    "rcqi-tmr": ("rcqi", "tmr"),
    "oqc-tmr": ("oqc", "tmr"),
    "oqc-rcqi-tmr": ("oqc", "rcqi", "tmr"),
    "spm-tmr": ("spm", "tmr"),
    "spm-rcqi-tmr": ("spm", "rcqi", "tmr"),
    "spm-oqc-tmr": ("spm", "oqc", "tmr"),
    "no-tmr": ("spm", "oqc", "rcqi"),
}


def add_variant_arguments(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--baseline", choices=BASELINES, help="Independent detector in Table 2")
    options.add_argument("--ablation", choices=ABLATIONS, help="RoCoDet component set in Table 5")


def configure_variant(config, args):
    if args.baseline:
        config["model"] = args.baseline
        config.pop("ablation", None)
    if args.ablation:
        if config["model"] != "rocodet":
            raise ValueError("Component ablations require a RoCoDet configuration")
        config["ablation"] = args.ablation
    return config
