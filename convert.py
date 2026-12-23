"""Convert an RVC .pth model to .onnx (runs once per model, on CPU)."""
import json, os
import torch
from infer.module import models


def convert(pth, out, t, head=0):
    cpt = torch.load(pth, map_location="cpu", weights_only=True)
    cfg = list(cpt["config"])
    cfg[-3] = cpt["weight"]["emb_g.weight"].shape[0]
    f0 = int(cpt.get("f0", 1))
    ver = cpt.get("version", "v1")
    name = "SynthesizerTrnMs%sNSFsid%s" % (768 if ver == "v2" else 256, "" if f0 else "_nono")
    args = (*cfg,)
    net = getattr(models, name)(*args, is_half=False)
    del net.enc_q
    net.load_state_dict(cpt["weight"], strict=False)
    net.eval().float()
    net.remove_weight_norm()

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, phone, length, *rest):
            # only synthesise frames after `head`; the rest is context we would throw away
            return self.net.infer(phone, length, *rest, skip_head=torch.tensor(head),
                                  return_length=torch.tensor(t - head))[0]

    dim = 768 if ver == "v2" else 256
    inputs = [torch.rand(1, t, dim), torch.tensor([t])]
    names = ["phone", "length"]
    if f0:
        inputs += [torch.randint(1, 255, (1, t)), torch.rand(1, t) * 300]
        names += ["pitch", "pitchf"]
    inputs.append(torch.tensor([0]))
    names.append("sid")
    with torch.no_grad():
        torch.onnx.export(Wrap(), tuple(inputs), out + ".tmp", input_names=names,
                          output_names=["audio"],
                          opset_version=17, dynamo=False)
    os.replace(out + ".tmp", out)
    with open(out + ".json", "w") as fh:
        json.dump({"sr": int(cfg[-1]), "f0": f0, "version": ver}, fh)
