# AIGI-26: A Benchmark for AI-Generated Image Detection Across Diverse Modern Generators

<p align="center">
  <a href="https://arxiv.org/pdf/2611.30236"><img src="https://img.shields.io/badge/ArXiv-B31B1B?logo=arxiv&logoColor=white" alt="ArXiv"></a>
  <a href="https://github.com/Dingding250/AIGI-26"><img src="https://img.shields.io/badge/Code-7F52FF?logo=github&logoColor=white" alt="Code"></a>
  <a href="https://huggingface.co/datasets/Kingsun250/AIGI-26"><img src="https://img.shields.io/badge/Model-369c2b?logo=huggingface" alt="Model"></a>
  <a href="https://huggingface.co/datasets/Kingsun250/AIGI-26"><img src="https://img.shields.io/badge/Dataset-007ACC?logo=huggingface" alt="Dataset"></a>
</p>

📄 AIGI-26: A Benchmark for AI-Generated Image Detection Across Diverse Modern Generators.

## 📊 Overview

### 📦 AIGI-26 Benchmark
AIGI-26 is a new benchmark for AI-generated image detection, comprising 253,200 real and generated images from 26 open-source and closed-source generators released between 2025 and 2026.

## Dataset size

| Split | Real images (`0_real`) | Generated images (`1_fake`) | Total files |
| --- | ---: | ---: | ---: |
| Train | 6,330 | 6,330 | 12,660 |
| Test (26 groups) | 120,270 | 120,270 | 240,540 |
| **Total** | **126,600** | **126,600** | **253,200** |

<img width="1297" height="708" alt="image" src="https://github.com/user-attachments/assets/40722582-bc0a-422e-81cc-2128ed9a70fb" />

## Directory layout and labels

```text
AIGI-26/
├── train/all/
│   ├── 0_real/
│   └── 1_fake/
└── test/
    └── <generator>/
        ├── 0_real/
        └── 1_fake/
```


## Generator index

The first column matches the directory names under `test/`. **Images per class** gives the count in each of the two folders. For example, 4,750 means 4,750 real images and 4,750 generated images.

For hosted models, the generator name links to the provider's documentation. The resource labels distinguish model weights from SDKs, example images, and independent benchmarks.

| Test directory | Images per class | GitHub | 🤗 Hugging Face |
| --- | ---: | --- | --- |
| `Boogu-Image-0.1-Turbo` | 4,750 | [Repository](https://github.com/boogu-project/Boogu-Image) | [Model weights](https://huggingface.co/Boogu/Boogu-Image-0.1-Turbo) |
| `ERNIE-Image` | 4,750 | [Repository](https://github.com/baidu/ERNIE-Image) | [Model weights](https://huggingface.co/baidu/ERNIE-Image) |
| `FLUX2-Klein` | 4,750 | [Repository](https://github.com/black-forest-labs/flux2) | [4B weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |
| [`Gemini-2.0-Flash`](https://developers.googleblog.com/generate-images-gemini-2-0-flash-preview/) | 4,104 | [Python SDK](https://github.com/googleapis/python-genai) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/Gemini-2.0-Flash.tar.gz) |
| `GLM-Image` | 4,750 | [Repository](https://github.com/zai-org/GLM-Image) | [Model weights](https://huggingface.co/zai-org/GLM-Image) |
| [`GPT-Image-1.5`](https://developers.openai.com/api/docs/models/gpt-image-1.5) | 4,104 | [Python SDK](https://github.com/openai/openai-python/blob/main/src/openai/resources/images.py) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/GPT-Image-1.5.tar.gz) |
| [`GPT-Image-2`](https://developers.openai.com/api/docs/models/gpt-image-2) | 4,750 | [Python SDK](https://github.com/openai/openai-python/blob/main/src/openai/resources/images.py) | [Rapidata benchmark](https://huggingface.co/datasets/Rapidata/text-to-image-human-feedback-benchmark) |
| `HiDream-O1-Image` | 4,750 | [Repository](https://github.com/HiDream-ai/HiDream-O1-Image) | [Model weights](https://huggingface.co/HiDream-ai/HiDream-O1-Image) |
| `HunyuanImage-3.0` | 4,750 | [Repository](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0) | [Model weights](https://huggingface.co/tencent/HunyuanImage-3.0) |
| [`Imagen-4-Ultra`](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/imagen/4-0-generate) | 4,104 | [Python SDK](https://github.com/googleapis/python-genai) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/imagen-4-ultra.tar.gz) |
| `Janus-Pro` | 4,750 | [Repository](https://github.com/deepseek-ai/Janus) | [7B weights](https://huggingface.co/deepseek-ai/Janus-Pro-7B) |
| `Krea-2-Turbo` | 4,750 | [Repository](https://github.com/krea-ai/krea-2) | [Model weights](https://huggingface.co/krea/Krea-2-Turbo) |
| `LongCat-Image` | 4,750 | [Repository](https://github.com/meituan-longcat/LongCat-Image) | [Model weights](https://huggingface.co/meituan-longcat/LongCat-Image) |
| `Lumina-Image-2.0` | 4,750 | [Repository](https://github.com/Alpha-VLLM/Lumina-Image-2.0) | [Model weights](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) |
| `Mage-Flow-Turbo` | 4,750 | [Repository](https://github.com/microsoft/Mage) | [Model weights](https://huggingface.co/microsoft/Mage-Flow-Turbo) |
| [`Midjourney-V7`](https://docs.midjourney.com/hc/en-us/articles/32199405667853-Version) | 4,750 | [Community prompts](https://github.com/Pixmind-io/awesome-midjourney-v7-example-prompts) | [Treasure benchmark](https://huggingface.co/datasets/ThreeLiu/Treasure) |
| [`Nano-Banana-2`](https://blog.google/innovation-and-ai/technology/ai/nano-banana-2/) | 4,104 | [Python SDK](https://github.com/googleapis/python-genai) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/Nano-Banana-2.tar.gz) |
| [`Nano-Banana-Pro`](https://blog.google/innovation-and-ai/products/nano-banana-pro/) | 4,750 | [Python SDK](https://github.com/googleapis/python-genai) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/Nano-Banana-Pro.tar.gz) |
| `OmniGen2` | 4,750 | [Repository](https://github.com/VectorSpaceLab/OmniGen2) | [Model weights](https://huggingface.co/OmniGen2/OmniGen2) |
| [`Qwen-Image-3.0`](https://www.alibabacloud.com/help/en/model-studio/qwen-image-generation-and-editing-api-reference) | 4,750 | [Qwen-Image family](https://github.com/QwenLM/Qwen-Image) | [Rapidata benchmark](https://huggingface.co/datasets/Rapidata/text-to-image-human-feedback-benchmark) |
| `SANA-1.5` | 4,750 | [Repository](https://github.com/NVlabs/Sana) | [4.8B weights](https://huggingface.co/Efficient-Large-Model/SANA1.5_4.8B_1024px) |
| `SD-3.5-Large` | 4,750 | [Repository](https://github.com/Stability-AI/sd3.5) | [Model weights](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) |
| [`Seedream-4.0`](https://seed.bytedance.com/en/seedream4_0/) | 4,750 | [API example](https://github.com/bytedance/agentkit-samples/blob/main/skills/byted-seedream-image-generate/SKILL.md) | [Technical report](https://huggingface.co/papers/2509.20427) |
| [`Seedream-4.5`](https://seed.bytedance.com/en/seedream4_5) | 4,104 | [API example](https://github.com/bytedance/agentkit-samples/blob/main/skills/byted-seedream-image-generate/SKILL.md) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/Seedream-4.5.tar.gz) |
| `SeFi-Image-Turbo` | 4,750 | [Repository](https://github.com/jmliu206/SeFi-Image) | [5B Turbo weights](https://huggingface.co/SeFi-Image/SeFi-Image-5B-turbo) |
| `Z-Image-Turbo` | 4,750 | [Repository](https://github.com/Tongyi-MAI/Z-Image) | [Model weights](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) |


### 📌 MAFDNet
We further propose MAFDNet, which integrates multi-view spatial forensic statistics with radial–directional spectral features. With only 1.04M parameters, MAFDNet achieves 88.5% Acc and 94.9% AP on the test set, while demonstrating strong cross-dataset generalization capability.

<img width="1330" height="749" alt="image" src="https://github.com/user-attachments/assets/dfd7b802-ebc6-47e5-a40f-0e560dd1e9f1" />

## 📊 Evaluation
<img width="1456" height="713" alt="image" src="https://github.com/user-attachments/assets/0ee053fc-4c12-4936-a27e-8aaa0194c23a" />
<img width="1510" height="475" alt="image" src="https://github.com/user-attachments/assets/a650d99c-60c9-40fa-8123-3b1289d99283" />
<img width="1023" height="798" alt="image" src="https://github.com/user-attachments/assets/6f72e12c-5e3a-481c-ad0b-91d4cc8c2cdf" />
<img width="1024" height="551" alt="image" src="https://github.com/user-attachments/assets/e93f8ae0-0e72-4fe5-afc2-c26d2313322c" />

## 😄 Acknowledgement

**Code:**

[AIGIBench](https://github.com/HorizonTEL/AIGIBench). 

**Datastes：**

[Treasure](https://github.com/ICTMCG/Fleet).

[DailyBench](https://dailybench.github.io/).

Huge thanks to the original authors for sharing their excellent work!

## 📝 Citation

```bibtex
@misc{ding2026aigi26benchmarkaigeneratedimage,
      title={AIGI-26: A Benchmark for AI-Generated Image Detection Across Diverse Modern Generators}, 
      author={Qishuai Ding and Yifeng Wang and Shichuang Xie and Yanli Ren and Guorui Feng},
      year={2026},
      eprint={2611.30236},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.30236}, 
}
```
