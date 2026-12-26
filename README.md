# deformable-detr-metal

A Metal kernel that speeds up Deformable DETR and Grounding DINO on Apple GPUs. It replaces one operation,
multi-scale deformable attention, and has the same layer name and arguments as
[kernels-community/deformable-detr](https://huggingface.co/kernels/kernels-community/deformable-detr), which covers
NVIDIA and AMD GPUs. It is for inference only.

## Speed

Median times for the whole model on an M2 (8-core GPU, 16 GB), PyTorch 2.16, float32:

| Model | Original | With this kernel | Speedup |
|---|---|---|---|
| Deformable DETR | 588 ms | 318 ms | 1.85x |
| Grounding DINO tiny | 904 ms | 620 ms | 1.46x |
| MM Grounding DINO tiny | 941 ms | 656 ms | 1.44x |
| OmDet-Turbo | 167 ms | 153 ms | 1.09x |
| RT-DETR R18 | 50.1 ms | 47.4 ms | 1.06x |
| PP-DocLayout V2, V3 and V4 | 142 to 183 ms | 138 to 180 ms | 1.02x to 1.03x |
| LW-DETR small | 35.2 ms | 34.5 ms | 1.02x |
| RF-DETR base | 70.7 ms | 70.6 ms | 1.00x |

The first three models run this operation in the encoder, over every position in the image, so they gain the most.
The others use it only in the decoder. All ten returned the same labelled boxes with and without the kernel on six
test images each. [CARD.md](CARD.md) has the checkpoints, the accuracy figures and the float16 results.

## Build

You need an Apple silicon Mac and
[kernel-builder](https://huggingface.co/docs/kernels/builder/writing-kernels). Xcode is not required, because
PyTorch compiles the shader when it first runs.

```bash
git clone https://github.com/Sreeyukth/deformable-detr-metal
cd deformable-detr-metal
kernel-builder build-and-copy -L
export LOCAL_KERNELS="Sreeyukth/deformable-detr-metal=$PWD/build"
```

`LOCAL_KERNELS` tells the `kernels` library to load your build instead of looking on the Hugging Face Hub.

## Use

```python
# pip install -U kernels transformers torch torchvision pillow
import torch
from kernels import LayerRepository, Mode, kernelize, use_kernel_mapping
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from transformers.image_utils import load_image

model_id = "IDEA-Research/grounding-dino-tiny"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, dtype=torch.float32).to("mps").eval()

repo = "Sreeyukth/deformable-detr-metal"
layer = LayerRepository(
    repo, layer_name="MultiScaleDeformableAttention", version=1, trust_remote_code=[repo]
)
mapping = {"MultiScaleDeformableAttention": {"mps": layer}}
with use_kernel_mapping(mapping, inherit_mapping=False):
    model = kernelize(model, mode=Mode.INFERENCE, device="mps")

image = load_image("http://images.cocodataset.org/val2017/000000039769.jpg")
inputs = processor(images=image, text="a cat. a remote control.", return_tensors="pt").to("mps")
with torch.inference_mode():
    outputs = model(**inputs)

result = processor.post_process_grounded_object_detection(
    outputs, inputs["input_ids"], threshold=0.4, text_threshold=0.3, target_sizes=[image.size[::-1]]
)[0]
print(result["text_labels"], result["boxes"])
```

## Test

With `LOCAL_KERNELS` set as above:

```bash
pip install pytest "kernels[benchmark]"
pytest tests
kernels benchmark "$PWD"
```

## Limits

- There is no backward pass. In training mode, `kernelize` keeps the original layer.
- The size of each attention head must be a multiple of 4.
- float16 and bfloat16 inputs are computed in float32 and converted back.
- It has been tested on one Mac (M2), with PyTorch 2.10 and 2.16.

## Files

- `torch-ext/deformable_detr_metal/msda.metal`: the shader
- `torch-ext/deformable_detr_metal/op.py`: input checks and the call into the shader
- `torch-ext/deformable_detr_metal/layers.py`: the layer that `kernelize` swaps in
- `CARD.md`: the template for the Hugging Face page

## Related work

[torch-ms-deform-attn](https://github.com/S-aiueo32/torch-ms-deform-attn) also has a Metal version of this operation,
with gradients. Use it if you need to train.

## License

[Apache 2.0](LICENSE)
