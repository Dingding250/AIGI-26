# AIGI-26: A Benchmark for AI-Generated Image Detection Across Diverse Modern Generators
<p align="center">
📄 Paper: (AIGI-26: A Benchmark for AI-Generated Image Detection Across Diverse Modern Generators. )
</p>

<p align="center">
  <a href="">
    <img src="https://github.com/user-attachments/assets/4d018eb4-8b8b-4da5-ae6c-2e340f9b8aca" height="80" alt="Shanghai University">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="">
    <img src="https://github.com/user-attachments/assets/33bdc265-d9cd-4fc2-9171-f08dfe41b818" height="80" alt="Tsinghua University">
  </a>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2611.30236"><img src="https://img.shields.io/badge/ArXiv-B31B1B?logo=arxiv&logoColor=white" alt="ArXiv"></a>
  <a href="https://github.com/Dingding250/AIGI-26"><img src="https://img.shields.io/badge/Code-7F52FF?logo=github&logoColor=white" alt="Code"></a>
  <a href="https://huggingface.co/datasets/Kingsun250/AIGI-26"><img src="https://img.shields.io/badge/Model-369c2b?logo=huggingface" alt="Model"></a>
  <a href="https://huggingface.co/datasets/Kingsun250/AIGI-26"><img src="https://img.shields.io/badge/Dataset-007ACC?logo=huggingface" alt="Dataset"></a>
</p>


~~Thank you all for your attention to the AIGI-26 dataset! Starting from December 1, 2026, we will begin uploading the dataset. Due to the large volume of data (over 300G) and network limitations, to avoid incomplete files caused by interrupted downloads, please apply for and download the data after the expected date of December 15, 2026.~~

~~Due to the network speed limitation, the data is still being uploaded. We will uniformly grant download permission once the entire upload is completed. Please stay tuned!~~

> [!IMPORTANT]
> 🎉 **Good News: AIGI-26 is now fully available!**
>
> All data files have been successfully uploaded and are now available for download. We welcome researchers to use AIGI-26 for evaluation and benchmarking.
>
> **Friendly Reminder:** Due to the large dataset size (over 300 GB), we recommend ensuring sufficient storage space and using a download tool that supports resumable downloads.
>
>  **Contact:** Due to a busy schedule with work and studies, the various sections of the project are being uploaded and refined gradually. If you have any suggestions or questions, please feel free to contact 932807796@qq.com. Thank you!

## 📦 AIGI-26 Benchmark
AIGI-26 is a new benchmark for AI-generated image detection, comprising 253,200 real and generated images from 26 open-source and closed-source generators released between 2025 and 2026.

## 📊 Dataset size

| Split | Real images (`0_real`) | Generated images (`1_fake`) | Total files |
| --- | ---: | ---: | ---: |
| Train | 6,330 | 6,330 | 12,660 |
| Test (26 groups) | 120,270 | 120,270 | 240,540 |
| **Total** | **126,600** | **126,600** | **253,200** |

<img width="1297" height="708" alt="image" src="https://github.com/user-attachments/assets/40722582-bc0a-422e-81cc-2128ed9a70fb" />

## 📁 Directory layout and labels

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

## ⚙️ Generator sources

The three tables follow the acquisition routes in the supplementary material (Table S1). The model resource in each row is the address cited in that table. Test counts are per class within each generator directory.

### Local generation

Images from these 15 generators were produced locally using the linked Hugging Face checkpoints.

| Test directory | Test images per class | Model resource (Table S1) | GitHub project |
| --- | ---: | --- | --- |
| `SANA-1.5` | 5,000 | [Efficient-Large-Model / SANA1.5-4.8B](https://huggingface.co/Efficient-Large-Model/SANA1.5_4.8B_1024px_diffusers) | [Repository](https://github.com/NVlabs/Sana) |
| `Janus-Pro` | 5,000 | [deepseek-ai / Janus-Pro-7B](https://huggingface.co/deepseek-ai/Janus-Pro-7B) | [Repository](https://github.com/deepseek-ai/Janus) |
| `Lumina-Image-2.0` | 5,000 | [Alpha-VLLM / Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) | [Repository](https://github.com/Alpha-VLLM/Lumina-Image-2.0) |
| `SD-3.5-Large` | 5,000 | [stabilityai / stable-diffusion-3.5-large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) | [Repository](https://github.com/Stability-AI/sd3.5) |
| `OmniGen2` | 5,000 | [OmniGen2 / OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) | [Repository](https://github.com/VectorSpaceLab/OmniGen2) |
| `LongCat-Image` | 5,000 | [meituan-longcat / LongCat-Image](https://huggingface.co/meituan-longcat/LongCat-Image) | [Repository](https://github.com/meituan-longcat/LongCat-Image) |
| `Z-Image-Turbo` | 5,000 | [Tongyi-MAI / Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | [Repository](https://github.com/Tongyi-MAI/Z-Image) |
| `Mage-Flow-Turbo` | 5,000 | [microsoft / Mage-Flow-Turbo](https://huggingface.co/microsoft/Mage-Flow-Turbo) | [Repository](https://github.com/microsoft/Mage) |
| `GLM-Image` | 5,000 | [zai-org / GLM-Image](https://huggingface.co/zai-org/GLM-Image) | [Repository](https://github.com/zai-org/GLM-Image) |
| `Boogu-Image-0.1-Turbo` | 5,000 | [Boogu / Boogu-Image-0.1-Turbo](https://huggingface.co/Boogu/Boogu-Image-0.1-Turbo) | [Repository](https://github.com/boogu-project/Boogu-Image) |
| `FLUX2-Klein` | 5,000 | [black-forest-labs / FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | [Repository](https://github.com/black-forest-labs/flux2) |
| `ERNIE-Image` | 5,000 | [baidu / ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image) | [Repository](https://github.com/baidu/ERNIE-Image) |
| `HiDream-O1-Image` | 5,000 | [HiDream-ai / HiDream-O1-Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image) | [Repository](https://github.com/HiDream-ai/HiDream-O1-Image) |
| `Krea-2-Turbo` | 5,000 | [krea / Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) | [Repository](https://github.com/krea-ai/krea-2) |
| `SeFi-Image-Turbo` | 5,000 | [SeFi-Image / SeFi-Image-5B-turbo](https://huggingface.co/SeFi-Image/SeFi-Image-5B-turbo) | [Repository](https://github.com/jmliu206/SeFi-Image) |

### API generation

Images from these six generators were obtained through APIs. HunyuanImage-3.0 has public weights, and the collection used its API.

| Test directory | Test images per class | Model resource (Table S1) | GitHub project |
| --- | ---: | --- | --- |
| `GPT-Image-2` | 5,000 | [OpenAI / GPT-Image-2](https://developers.openai.com/api/docs/models/gpt-image-2) | — |
| `Qwen-Image-3.0` | 5,000 | [Alibaba / Qwen image API](https://www.alibabacloud.com/help/en/model-studio/image-model/) | — |
| `Seedream-4.0` | 5,000 | [ByteDance / Seedream-4.0](https://seed.bytedance.com/en/seedream4_0) | — |
| `Nano-Banana-Pro` | 5,000 | [Google / Gemini image API](https://ai.google.dev/gemini-api/docs/models) | — |
| `Midjourney-V7` | 5,000 | [Midjourney / V7](https://docs.midjourney.com/hc/en-us/articles/32199405667853-Version) | — |
| `HunyuanImage-3.0` | 5,000 | [Tencent / HunyuanImage-3.0](https://huggingface.co/tencent/HunyuanImage-3.0) | [Repository](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0) |

### Images reused from T2I-CoReBench

These five subsets use existing outputs from T2I-CoReBench. The final column links to the corresponding image archive on Hugging Face.

| Test directory | Test images per class | Model resource (Table S1) | 🤗 Source images |
| --- | ---: | --- | --- |
| `Seedream-4.5` | 4,320 | [ByteDance / Seedream-4.5](https://seed.bytedance.com/en/seedream4_5) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/Seedream-4.5.tar.gz) |
| `GPT-Image-1.5` | 4,320 | [OpenAI / GPT-Image-1.5](https://developers.openai.com/api/reference/resources/images/methods/generate) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/GPT-Image-1.5.tar.gz) |
| `Imagen-4-Ultra` | 4,320 | [Google / Imagen 4 Ultra](https://ai.google.dev/gemini-api/docs/models/imagen) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/imagen-4-ultra.tar.gz) |
| `Gemini-2.0-Flash` | 4,320 | [Google / Gemini image API](https://ai.google.dev/gemini-api/docs/models) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/Gemini-2.0-Flash.tar.gz) |
| `Nano-Banana-2` | 4,320 | [Google / Gemini image API](https://ai.google.dev/gemini-api/docs/models) | [CoReBench images](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/blob/main/Nano-Banana-2.tar.gz) |



## 📌 MAFDNet
We further propose MAFDNet, which integrates multi-view spatial forensic statistics with radial–directional spectral features. With only 1.04M parameters, MAFDNet achieves 88.5% Acc and 94.9% AP on the test set, while demonstrating strong cross-dataset generalization capability.

<img width="1330" height="749" alt="image" src="https://github.com/user-attachments/assets/dfd7b802-ebc6-47e5-a40f-0e560dd1e9f1" />

## 📊 Evaluation
<img width="1456" height="713" alt="image" src="https://github.com/user-attachments/assets/0ee053fc-4c12-4936-a27e-8aaa0194c23a" />
<img width="1510" height="475" alt="image" src="https://github.com/user-attachments/assets/a650d99c-60c9-40fa-8123-3b1289d99283" />
<img width="1023" height="798" alt="image" src="https://github.com/user-attachments/assets/6f72e12c-5e3a-481c-ad0b-91d4cc8c2cdf" />
<img width="1024" height="551" alt="image" src="https://github.com/user-attachments/assets/e93f8ae0-0e72-4fe5-afc2-c26d2313322c" />

## 😄 Acknowledgement

**Code:**

[AIGIBench](https://github.com/HorizonTEL/AIGIBench)

**Data：**

[LAION-Aesthetics](https://github.com/barionleg/LAION-Aesthetics)

[T2I-CoReBench](https://github.com/KlingAIResearch/T2I-CoReBench)

[Treasure](https://github.com/ICTMCG/Fleet)

[DailyBench](https://dailybench.github.io/)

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

## ⚠️ Terms of use
AIGI-26 is exclusively for scientific research and is prohibited for commercial use. This includes selling or licensing the dataset for a fee, as well as incorporating any part of the dataset into commercial products or services. Users must respect the relevant copyrights and the terms of the original image and model providers. In publications using this dataset, please indicate the source. Thank you for your cooperation!

