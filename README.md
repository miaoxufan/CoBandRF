# CoBandRF: Unaligned Medical Image Fusion via Directed Cross-Band Routing and Band-Wise Residual Supervision

CoBandRF aligns a moving source image to a fixed MRI and fuses the pair on the MRI grid. A coarse-to-fine displacement field resamples the source image once. The aligned pair supplies both a shared mean image and three additive frequency bands.

![Band-wise residuals and cross-band information exchange](assets/fig1_mechanism.png)

At each pixel, each target band selects a mixture of low-, mid-, and high-frequency features. An independent head combines that mixture with the target band's own features. The three residuals correct the shared mean image.

![CoBandRF architecture](assets/fig2_architecture.png)

## Forward pass

Install PyTorch with `pip install -r requirements.txt`. The example checks the interface with random inputs. The model is initialized from scratch, so the output does not represent paper results.

```python
import torch
from cobandrf import CoBandRF

model = CoBandRF().eval()
fixed = torch.rand(1, 1, 256, 256)
moving = torch.rand_like(fixed)

with torch.inference_mode():
    result = model(fixed, moving)

registered = result["registered"]
fused = result["fused"]
```

Use matching single-channel tensors of shape `N × 1 × H × W` in [0, 1], with both spatial dimensions at least 32. The returned `flow` gives backward sampling offsets in pixels (x, y). The `routing` tensor has shape `N × 3 × 3 × H × W`, with target rows and source columns. Both axes and the channels of `band_delta` follow low, mid, high order.

## Citation

Bibliographic details will be added when available.

```bibtex
@article{CoBandRF,
  title = {{CoBandRF}: Unaligned Medical Image Fusion via Directed Cross-Band Routing and Band-Wise Residual Supervision},
  author = {TBD},
  journal = {TBD},
  year = {TBD}
}
```
