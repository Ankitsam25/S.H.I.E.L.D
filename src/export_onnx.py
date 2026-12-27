"""Export the trained networks to ONNX for fast CPU use, and check they give the same answers."""
import numpy as np, onnxruntime as ort, torch
import eyenet
from model import TwoStreamSHIELD
from vision import ROOT
def export(net, weights, out, inputs, names):
    net.load_state_dict(torch.load(weights, weights_only=True)); net.eval()
    torch.onnx.export(net, inputs, str(out), input_names=names, output_names=["out"], dynamo=False, opset_version=17)
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {n: x.numpy() for n, x in zip(names, inputs)})[0]
    with torch.inference_mode(): diff = np.abs(got - net(*inputs).numpy()).max()
    print(out.name, "max difference", diff); assert diff < 1e-3
if __name__ == "__main__":
    M = ROOT / "models"; torch.manual_seed(0)
    export(eyenet.build(), eyenet.FILE, M/"eyenet.onnx", (torch.randn(2, 3, 96, 96),), ["eyes"])
    export(TwoStreamSHIELD(False), M/"shield_final.pth", M/"shield_final.onnx", (torch.randn(1, 3, 224, 224), torch.randn(1, 3, 224, 224)), ["face", "eyes"])
