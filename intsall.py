import launch

if not launch.is_installed("insightface"):
    launch.run_pip("install insightface", "InsightFace requirement for standalone FaceSwap API")

if not launch.is_installed("onnx"):
    launch.run_pip("install onnx", "ONNX requirement for standalone FaceSwap API")