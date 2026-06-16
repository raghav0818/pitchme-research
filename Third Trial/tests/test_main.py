from src.main import build_parser


def test_parser_defaults():
    args = build_parser().parse_args(["video.mp4"])
    assert args.fps == 5.0
    assert args.keyframes == 8
    assert args.no_vlm is False
    assert args.vlm_model is None
    assert args.outdir == "outputs"


def test_parser_no_vlm_flag():
    args = build_parser().parse_args(["video.mp4", "--no-vlm", "--keyframes", "4"])
    assert args.no_vlm is True
    assert args.keyframes == 4
