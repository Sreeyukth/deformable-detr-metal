---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}tags:
- metal
- mps
- apple-silicon
- object-detection
---

# Deformable attention for Apple GPUs

A Metal kernel for multi-scale deformable attention, the operation at the heart of Grounding DINO and
Deformable DETR. It has the same layer name and arguments as
[kernels-community/deformable-detr](https://huggingface.co/kernels/kernels-community/deformable-detr),
which covers NVIDIA and AMD GPUs.

It is for inference only and has no backward pass.

## Use it with Grounding DINO

```python
# pip install -U kernels transformers torch torchvision pillow
import torch
from kernels import LayerRepository, Mode, kernelize, use_kernel_mapping
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from transformers.image_utils import load_image

model_id = "IDEA-Research/grounding-dino-tiny"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, dtype=torch.float32).to("mps").eval()

repo = "{{ repo_id }}"
layer = LayerRepository(
    repo,
    layer_name="MultiScaleDeformableAttention",
    version={{ version }},
    trust_remote_code=[repo],
)
mapping = {"MultiScaleDeformableAttention": {"mps": layer} }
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

`kernelize` may log that it found no kernel for other layers such as `GeLU`. Those layers keep their
original code.

## Speed

Median times on an M2 with an 8-core GPU and 16 GB of memory, PyTorch 2.16, float32:

| Model | Original | With this kernel | Speedup |
|---|---|---|---|
| Deformable DETR (`SenseTime/deformable-detr`) | 588 ms | 318 ms | 1.85x |
| Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`) | 904 ms | 620 ms | 1.46x |
| MM Grounding DINO tiny (`openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det`) | 941 ms | 656 ms | 1.44x |
| OmDet-Turbo (`omlab/omdet-turbo-swin-tiny-hf`) | 167 ms | 153 ms | 1.09x |
| RT-DETR R18 (`PekingU/rtdetr_r18vd`) | 50.1 ms | 47.4 ms | 1.06x |
| PP-DocLayoutV2 (`PaddlePaddle/PP-DocLayoutV2_safetensors`) | 154 ms | 149 ms | 1.03x |
| PP-DocLayoutV4 (`PaddlePaddle/PP-DocLayoutV4_safetensors`) | 142 ms | 138 ms | 1.03x |
| PP-DocLayoutV3 (`PaddlePaddle/PP-DocLayoutV3_safetensors`) | 183 ms | 180 ms | 1.02x |
| LW-DETR small (`AnnaZhang/lwdetr_small_60e_coco`) | 35.2 ms | 34.5 ms | 1.02x |
| RF-DETR base (`Roboflow/rf-detr-base`) | 70.7 ms | 70.6 ms | 1.00x |

The kernel is worth using for the first three. They run deformable attention in the encoder, over every position
in the image. The other seven use it only in the decoder, on 300 to 900 queries, so there is little time to
save.

The operation alone, on inputs captured from Grounding DINO:

| | Original | This kernel | Speedup |
|---|---|---|---|
| Encoder layer (17,821 queries) | 46.8 ms | 2.6 ms | 18x |
| Decoder layer (900 queries) | 3.3 ms | 0.3 ms | 10x |

`kernels benchmark` uses random sampling points, which are harder on the memory cache, and shows about 9x and 7x.
Other chips have not been measured.

## Accuracy

In float32, outputs match a float64 CPU reference to within 1e-4, including sampling points outside the image.
This was checked on 8,000 random inputs of varying shape, float16 ones included (those match to within 1e-3).

In float32, all ten models above returned the same labelled boxes with and without the kernel, on six COCO photos
or, for PP-DocLayout, six pages of research papers. The largest differences, both in Grounding DINO, were 0.02
pixels and 0.0005 in score.

In float16 and under autocast, detections close to the score threshold can differ from the original's because of
rounding. Against their float32 results, the float16 detections of LW-DETR, MM Grounding DINO and the three
PP-DocLayout models were about as accurate with the kernel as without it.

## Limits

- Inference only. In training mode, `kernelize` keeps the original layer.
- The size of each attention head must be a multiple of 4.
- float16 and bfloat16 inputs are computed in float32 and converted back, because half precision cannot
  place sampling points accurately. Under autocast the output is float32, like the original layer.
- The shader is compiled the first time it runs in each process.
- Tested on one Mac (M2), with PyTorch 2.10 and 2.16.

## Related work

[torch-ms-deform-attn](https://github.com/S-aiueo32/torch-ms-deform-attn) also has a Metal version of this
operation, with gradients. Use it if you need to train.
{% if functions %}

## Available functions

{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% endif %}
{% if layers %}

## Available layers

{% for layer in layers %}
- `{{ layer }}`
{% endfor %}
{% endif %}
{% if has_benchmark %}

## Benchmark

```bash
pip install -U "kernels[benchmark]"
kernels benchmark {{ repo_id }} --version {{ version }}
```
{% endif %}
