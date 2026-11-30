# InternImage for Semantic Segmentation

This folder contains the implementation of the InternImage for semantic segmentation.

Our segmentation code is developed on top of [MMSegmentation v0.27.0](https://github.com/open-mmlab/mmsegmentation/tree/v0.27.0).

<!-- TOC -->

- [Robustness rebuttal](#robustness-rebuttal)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Released Models](#released-models)
- [Evaluation](#evaluation)
- [Training](#training)
- [Manage Jobs with Slurm](#manage-jobs-with-slurm)
- [Image Demo](#image-demo)
- [Export](#export)

<!-- TOC -->

## Robustness rebuttal

This section is the WACV rebuttal on Mask2Former + InternImage-H. Every model is trained dense. At test time the original RGB image is sparsified with `SparsifyRGB` at 0.0, 0.1, ..., 0.9, and each checkpoint is scored on Cityscapes val, ACDC rain, fog, night, and snow, and Dark Zurich val. The wide table is [REBUTTAL_RESULTS.csv](REBUTTAL_RESULTS.csv).

The base config for every setting is [configs/cityscapes/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.py](configs/cityscapes/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.py). The optimizer used here is AdamW at `1e-5`, layer decay 0.95, 80k iterations, crop 1024, batch size 1. Slurm scripts assume the `internimage` conda environment and this cluster's H100 partition `gpu-vram-94gb`. Dataset and checkpoint paths below are the ones these scripts use. Change them before running somewhere else.

DCNv3 is built for compute capabilities 8.6 and 9.0 (`segmentation/ops_dcnv3/make.sh`). `FORCE_CUDA=1` lets `setup.py` compile the CUDA extension when the build machine has a CUDA toolkit but no visible GPU. The local CUDA 12.4 toolkit and MMCV rebuild trees under `ops_cuda_rebuttal/` are gitignored. The small checkers in that folder are tracked, and the training scripts call `ops_cuda_rebuttal/validate_cuda_extensions.py` before a job starts.

### Our preprocessing settings

These three train on the Cityscapes recipe in the base config and keep the best Cityscapes-val checkpoint.

| Setting | `--preprocessing` | `--conventional_contrast_type` | `--depth` | Train script | Test script |
| --- | --- | --- | --- | --- | --- |
| Edge or frequency on RGB | `baseline` | `canny`, `sobel`, `sobel_per_channel`, `fourier_high_pass` | omitted | `train_baseline_rebuttal.sh` | `test_baseline_rebuttal.sh` |
| Same operators after a learned front end | `black_white` or `color_opponency` | the four names above | `0` | `train_with_preprocessing_rebuttal.sh` | `test_with_preprocessing_rebuttal.sh` |
| Color opponency alone | `color_opponency` | omitted | `0` | `train_color_opponency_isolated_rebuttal.sh` | `test_color_opponency_isolated_rebuttal.sh` |

Array index order is seed, then preprocessing, then operator. Seeds are 0, 1, 2.

```bash
cd segmentation
sbatch train_baseline_rebuttal.sh
sbatch train_with_preprocessing_rebuttal.sh
sbatch train_color_opponency_isolated_rebuttal.sh
```

`train_baseline_rebuttal.sh` submits array tasks 1-11. Task 0 would be baseline Canny, seed 0, and that run was already finished when the array was narrowed. The other two scripts submit their full arrays.

A single training command looks like this:

```bash
python train.py configs/cityscapes/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.py \
    --work-dir work_dirs/baseline/canny/seed_0 \
    --seed 0 --deterministic \
    --preprocessing baseline \
    --conventional_contrast_type canny \
    --cfg-options data.workers_per_gpu=32
```

Testing loads the single `best_mIoU_iter_*.pth` in that work directory and repeats it at every sparsity. Results land in `work_dirs/testing_preprocessing_with_sparsity/`.

Rebuild only the original preprocessing rows with:

```bash
python collect_rebuttal_results.py
```

That command rewrites `REBUTTAL_RESULTS.csv` from the original sweep. Run the reviewer merge in the next section afterwards if those rows should stay in the same file.

### Reviewer baselines

Five published methods were reimplemented on this Mask2Former + InternImage-H model. Training is dense. Testing uses the same RGB sparsity sweep and the same six evaluation sets. Code lives in [reviewer_baselines/](reviewer_baselines/) and [configs/reviewer_baselines/](configs/reviewer_baselines/). Upstream checkouts used while writing that code are in `third_party/` at the commits listed below. Their `.git` directories stay local and are not part of this repository.

| Method | Train data | Initialization | Checkpoint used at test | Config |
| --- | --- | --- | --- | --- |
| EED | Cityscapes `train` + `train_extra`, after mild edge-enhancing diffusion | random backbone and head | the one `best_mIoU_iter_*.pth` | `configs/reviewer_baselines/eed_internimage_h.py` |
| PASTA | GTA5 RobustNet train split, 12,403 images | `internimage_h_jointto22k_384.pth`, random head | `latest.pth` only when it points at `iter_80000.pth` | `configs/reviewer_baselines/pasta_internimage_h.py` |
| FSDR | all 24,966 GTA5 images | same 22K backbone | same 80k rule | `configs/reviewer_baselines/fsdr_internimage_h.py` |
| AdvStyle | all 24,966 GTA5 images | same 22K backbone | same 80k rule | `configs/reviewer_baselines/advstyle_internimage_h.py` |
| TLDR | GTA5 RobustNet train split | same 22K backbone | same 80k rule | `configs/reviewer_baselines/tldr_internimage_h.py` |

GTA5 is downloaded by `reviewer_baselines/download_gta.sh` into `/ceph/sagnihot/datasets/gta5` and converted to Cityscapes trainIds by `reviewer_baselines/prepare_gta.py`. Splits are `splits/all.txt` (24,966) and `splits/robustnet_train.txt` (12,403). Mild EED images are written to `/ceph/sagnihot/datasets/cityscapes_eed_mild` by `reviewer_baselines/run_eed.py`. The backbone file is `/ceph/sagnihot/projects/InternImage/pretrained_checkpoint/internimage_h_jointto22k_384.pth`. TLDR also needs PhotoWCT weights at `pretrained_checkpoint/photo_wct.pth` and ImageNet images as style sources. FSDR reads ImageNet images when it refreshes its spectrum mask.

Launch one method and one seed directly:

```bash
METHOD=pasta NO_VALIDATE=1 sbatch --array=0-2 reviewer_baselines/train.sbatch
METHOD=pasta sbatch --array=0-2 reviewer_baselines/test.sbatch
```

`NO_VALIDATE=1` matches the GTA runs. EED keeps Cityscapes validation, so leave `NO_VALIDATE` unset for EED. The test script skips a sparsity whose `post_validation_results.csv` already exists.

The supervisor submits whatever is still missing and wakes every 10 minutes:

```bash
python reviewer_baselines/campaign.py
# one pass:
python reviewer_baselines/campaign.py --once
```

It will not resubmit a finished seed. A `deterministic_failure` marker in a seed directory stops that seed until the training code is newer than the marker. State is written to `work_dirs/reviewer_baselines/campaign_state.json`, which is gitignored with the rest of `work_dirs/`.

After a method has all three seeds and all ten sparsities, merge it into the results table:

```bash
python collect_rebuttal_results.py --campaign reviewer
```

This replaces only rows whose `method` is `eed`, `pasta`, `fsdr`, `advstyle`, or `tldr`, and only for methods that are complete. It also writes `work_dirs/reviewer_baselines/reviewer_results.csv`.

The corrected 192-component FSDR campaign is separate and does not call that collector. It writes `CORRECTED_REBUTTAL_RESULTS.csv` from `collect_corrected_fsdr.py` and never changes `REBUTTAL_RESULTS.csv`.

```bash
python reviewer_baselines/fsdr_corrected_campaign.py
python collect_corrected_fsdr.py
```

Where each method's math lives in this repo:

- EED diffusion: `reviewer_baselines/run_eed.py`, adapted from `third_party/eed/`.
- PASTA and the RobustNet color jitter and Gaussian blur: `reviewer_baselines/transforms.py`, adapted from `third_party/pasta_robustnet/datasets/pasta.py` and that repo's loader. Official settings used here are `alpha=3`, `k=2`, `beta=0.25`, applied to every full image before geometric augmentation.
- FSDR spectrum randomization and the spectrum-label mask: `reviewer_baselines/fsdr_frequency.py` and `FSDRSegmentor` in `reviewer_baselines/segmentors.py`. The corrected model decomposes each normalized RGB image into 192 spatial frequency components (64 bands for each of the three colors) and expands only the ImageNet-22K input projection to 192 channels by repeating each RGB filter across that color's 64 bands. Spectrum analysis keeps the fixed middle-band mask. Spectrum learning ranks `sum(-A E)` over those 192 components, with `p=0.5`, and starts after iteration 24,966. Histogram matching stays in the `[0, 1]` image and is not used at inference. The corrected runs live under `work_dirs/reviewer_baselines_corrected/fsdr/` and are supervised by `reviewer_baselines/fsdr_corrected_campaign.py`. The earlier 3-channel FSDR checkpoints are left in place.
- AdvStyle: `AdvStyleSegmentor` in `reviewer_baselines/segmentors.py`. One ascent step on channel mean and standard deviation with `gamma=3`, then `L(x) + L(x+)`. The two views are backwarded separately because `autograd.grad` cannot go through InternImage checkpointing.
- TLDR: `TLDRSegmentor` in `reviewer_baselines/segmentors.py` and PhotoWCT in `reviewer_baselines/photowct/`. Stylization runs on RGB in `[0, 1]`. The stylized image is then ImageNet-normalized for InternImage. Task weights are 0.5/0.5. A bad PhotoWCT factorization is rejected, and a step that still cannot stylize keeps the original image.

### Papers and source repositories

| Method | Paper | Code this implementation was adapted from |
| --- | --- | --- |
| EED | Heinert, Rottmann, Maag, and Kahl, [Reducing Texture Bias of Deep Neural Networks via Edge Enhancing Diffusion](https://ebooks.iospress.nl/doi/10.3233/FAIA240540), ECAI 2024 | [eheinert/reducing-texture-bias-of-dnns-via-eed](https://github.com/eheinert/reducing-texture-bias-of-dnns-via-eed) at `8e98d5a`, vendored in `third_party/eed` |
| FSDR | Huang, Guan, Xiao, and Lu, [FSDR: Frequency Space Domain Randomization for Domain Generalization](https://arxiv.org/abs/2103.02370), CVPR 2021 | [jxhuang0508/FSDR](https://github.com/jxhuang0508/FSDR) at `254919b`, vendored in `third_party/fsdr` |
| PASTA | Chattopadhyay, Sarangmath, Vijaykumar, and Hoffman, [PASTA: Proportional Amplitude Spectrum Training Augmentation for Syn-to-Real Domain Generalization](https://arxiv.org/abs/2212.00979), ICCV 2023. Open-access copy: [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Chattopadhyay_PASTA_Proportional_Amplitude_Spectrum_Training_Augmentation_for_Syn-to-Real_Domain_Generalization_ICCV_2023_paper.html) | Algorithm repository [prithv1/PASTA](https://github.com/prithv1/PASTA). The segmentation loader used here is [ksarangmath/PASTA_robustnet](https://github.com/ksarangmath/PASTA_robustnet) at `83908cc`, vendored in `third_party/pasta_robustnet`. That loader sits on [RobustNet](https://github.com/shachoi/RobustNet) ([paper](https://arxiv.org/abs/2103.15597)) |
| AdvStyle | Zhong, Zhao, Lee, and Sebe, [Adversarial Style Augmentation for Domain Generalized Urban-Scene Segmentation](https://arxiv.org/abs/2207.04892), NeurIPS 2022 | No official segmentation repository was used. The step is the paper's procedure, implemented in `reviewer_baselines/segmentors.py` |
| TLDR | Sunghwan Kim, Dae-hwan Kim, and Hoseong Kim, [Texture Learning Domain Randomization for Domain Generalized Segmentation](https://arxiv.org/abs/2303.11546), ICCV 2023. Open-access copy: [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Kim_Texture_Learning_Domain_Randomization_for_Domain_Generalized_Segmentation_ICCV_2023_paper.html) | [ssssshwan/TLDR](https://github.com/ssssshwan/TLDR) at `e7b1c55`, vendored in `third_party/tldr`. PhotoWCT follows the stylization used by that code and by [NVIDIA FastPhotoStyle](https://github.com/NVIDIA/FastPhotoStyle) |

## Installation

- Clone this repository:

```bash
git clone https://github.com/OpenGVLab/InternImage.git
cd InternImage
```

- Create a conda virtual environment and activate it:

```bash
conda create -n internimage python=3.9
conda activate internimage
```

- Install `CUDA>=10.2` with `cudnn>=7` following
  the [official installation instructions](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html)
- Install `PyTorch>=1.10.0` and `torchvision>=0.9.0` with `CUDA>=10.2`:

For examples, to install `torch==1.11` with `CUDA==11.3`:

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113  -f https://download.pytorch.org/whl/torch_stable.html
```

- Install other requirements:

  note: conda opencv will break torchvision as not to support GPU, so we need to install opencv using pip.

```bash
conda install -c conda-forge termcolor yacs pyyaml scipy pip -y
pip install opencv-python
```

- Install `timm`, `mmcv-full` and \`mmsegmentation':

```bash
pip install -U openmim
mim install mmcv-full==1.5.0
mim install mmsegmentation==0.27.0
pip install timm==0.6.11 mmdet==2.28.1
```

- Install other requirements:

```bash
pip install opencv-python termcolor yacs pyyaml scipy
# Please use a version of numpy lower than 2.0
pip install numpy==1.26.4
pip install pydantic==1.10.13
```

- Compile CUDA operators

Before compiling, please use the `nvcc -V` command to check whether your `nvcc` version matches the CUDA version of PyTorch.

```bash
cd ./ops_dcnv3
sh ./make.sh
# unit test (should see all checking is True)
python test.py
```

- You can also install the operator using precompiled `.whl` files
  [DCNv3-1.0-whl](https://github.com/OpenGVLab/InternImage/releases/tag/whl_files)

## Data Preparation

Prepare datasets according to the [guidelines](https://github.com/open-mmlab/mmsegmentation/blob/master/docs/en/dataset_prepare.md#prepare-datasets) in MMSegmentation.

## Released Models

<details open>
<summary> Dataset: ADE20K </summary>
<br>
<div>

|   method    |    backbone    | resolution | mIoU (ss/ms) | #param | FLOPs |                                       Config                                        |                                                                                                                       Download                                                                                                                       |
| :---------: | :------------: | :--------: | :----------: | :----: | :---: | :---------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
|   UperNet   | InternImage-T  |  512x512   | 47.9 / 48.1  |  59M   | 944G  |         [config](./configs/ade20k/upernet_internimage_t_512_160k_ade20k.py)         |              [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_t_512_160k_ade20k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_t_512_160k_ade20k.log.json)              |
|   UperNet   | InternImage-S  |  512x512   | 50.1 / 50.9  |  80M   | 1017G |         [config](./configs/ade20k/upernet_internimage_s_512_160k_ade20k.py)         |              [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_s_512_160k_ade20k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_s_512_160k_ade20k.log.json)              |
|   UperNet   | InternImage-B  |  512x512   | 50.8 / 51.3  |  128M  | 1185G |         [config](./configs/ade20k/upernet_internimage_b_512_160k_ade20k.py)         |              [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_b_512_160k_ade20k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_b_512_160k_ade20k.log.json)              |
|   UperNet   | InternImage-L  |  640x640   | 53.9 / 54.1  |  256M  | 2526G |         [config](./configs/ade20k/upernet_internimage_l_640_160k_ade20k.py)         |              [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_l_640_160k_ade20k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_l_640_160k_ade20k.log.json)              |
|   UperNet   | InternImage-XL |  640x640   | 55.0 / 55.3  |  368M  | 3142G |        [config](./configs/ade20k/upernet_internimage_xl_640_160k_ade20k.py)         |             [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_xl_640_160k_ade20k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_xl_640_160k_ade20k.log.json)             |
|   UperNet   | InternImage-H  |  896x896   | 59.9 / 60.3  | 1.12B  | 3566G |         [config](./configs/ade20k/upernet_internimage_h_896_160k_ade20k.py)         |              [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_h_896_160k_ade20k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_h_896_160k_ade20k.log.json)              |
| Mask2Former | InternImage-H  |  896x896   | 62.6 / 62.9  | 1.31B  | 4635G | [config](./configs/ade20k/mask2former_internimage_h_896_80k_cocostuff2ade20k_ss.py) | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/mask2former_internimage_h_896_80k_cocostuff2ade20k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/mask2former_internimage_h_896_80k_cocostuff2ade20k.log.json) |

</div>

</details>

<details>
<summary> Dataset: Cityscapes </summary>
<br>
<div>

|    method     |    backbone    | resolution | mIoU (ss/ms)  | #params | FLOPs |                                             Config                                             |                                                                                                                                 Download                                                                                                                                 |
| :-----------: | :------------: | :--------: | :-----------: | :-----: | :---: | :--------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
|    UperNet    | InternImage-T  |  512x1024  | 82.58 / 83.40 |   59M   | 1889G |        [config](./configs/cityscapes/upernet_internimage_t_512x1024_160k_cityscapes.py)        |               [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_t_512x1024_160k_cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_t_512x1024_160k_cityscapes.log.json)               |
|    UperNet    | InternImage-S  |  512x1024  | 82.74 / 83.45 |   80M   | 2035G |        [config](./configs/cityscapes/upernet_internimage_s_512x1024_160k_cityscapes.py)        |               [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_s_512x1024_160k_cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_s_512x1024_160k_cityscapes.log.json)               |
|    UperNet    | InternImage-B  |  512x1024  | 83.18 / 83.97 |  128M   | 2369G |        [config](./configs/cityscapes/upernet_internimage_b_512x1024_160k_cityscapes.py)        |               [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_b_512x1024_160k_cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_b_512x1024_160k_cityscapes.log.json)               |
|    UperNet    | InternImage-L  |  512x1024  | 83.68 / 84.41 |  256M   | 3234G |        [config](./configs/cityscapes/upernet_internimage_l_512x1024_160k_cityscapes.py)        |               [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_l_512x1024_160k_cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_l_512x1024_160k_cityscapes.log.json)               |
|   UperNet\*   | InternImage-L  |  512x1024  | 85.94 / 86.22 |  256M   | 3234G |   [config](./configs/cityscapes/upernet_internimage_l_512x1024_160k_mapillary2cityscapes.py)   |    [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_l_512x1024_160k_mapillary2cityscapes.pth)  \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_l_512x1024_160k_mapillary2cityscapes.log.json)     |
|    UperNet    | InternImage-XL |  512x1024  | 83.62 / 84.28 |  368M   | 4022G |       [config](./configs/cityscapes/upernet_internimage_xl_512x1024_160k_cityscapes.py)        |              [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_xl_512x1024_160k_cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_xl_512x1024_160k_cityscapes.log.json)              |
|   UperNet\*   | InternImage-XL |  512x1024  | 86.20 / 86.42 |  368M   | 4022G |  [config](./configs/cityscapes/upernet_internimage_xl_512x1024_160k_mapillary2cityscapes.py)   |    [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_xl_512x1024_160k_mapillary2cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/upernet_internimage_xl_512x1024_160k_mapillary2cityscapes.log.json)    |
|  SegFormer\*  | InternImage-L  |  512x1024  | 85.16 / 85.67 |  220M   | 1580G |  [config](./configs/cityscapes/segformer_internimage_l_512x1024_160k_mapillary2cityscapes.py)  |   [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/segformer_internimage_l_512x1024_160k_mapillary2cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/segformer_internimage_l_512x1024_160k_mapillary2cityscapes.log.json)   |
|  SegFormer\*  | InternImage-XL |  512x1024  | 85.41 / 85.93 |  330M   | 2364G | [config](./configs/cityscapes/segformer_internimage_xl_512x1024_160k_mapillary2cityscapes.py)  |  [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/segformer_internimage_xl_512x1024_160k_mapillary2cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/segformer_internimage_xl_512x1024_160k_mapillary2cityscapes.log.json)  |
| Mask2Former\* | InternImage-H  | 1024x1024  | 86.37 / 86.96 |  1094M  | 7878G | [config](./configs/cityscapes/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.py) | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.log.json) |

\* denotes the model is trained using extra Mapillary dataset.

</div>

</details>

<details>
<summary> Dataset: COCO-Stuff-164K </summary>
<br>
<div>

|   method    |   backbone    | resolution | mIoU (ss/ms) | #params | FLOPs |                                        Config                                         |                                                                                                                    Download                                                                                                                    |
| :---------: | :-----------: | :--------: | :----------: | :-----: | :---: | :-----------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Mask2Former | InternImage-H |  896x896   | 52.6 / 52.8  |  1.31B  | 4635G | [config](./configs/coco_stuff164k/mask2former_internimage_h_896_80k_cocostuff164k.py) | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/mask2former_internimage_h_896_80k_cocostuff164k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/mask2former_internimage_h_896_80k_cocostuff164k.log.json) |

</div>

</details>

<details>
<summary> Dataset: COCO-Stuff-10K </summary>
<br>
<div>

|   method    |   backbone    | resolution | mIoU (ss/ms) | #params | FLOPs |                                           Config                                            |                                                                                                                           Download                                                                                                                           |
| :---------: | :-----------: | :--------: | :----------: | :-----: | :---: | :-----------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Mask2Former | InternImage-H |  512x512   | 59.2 / 59.6  |  1.28B  | 1528G | [config](./configs/coco_stuff10k/mask2former_internimage_h_512_40k_cocostuff164k_to_10k.py) | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/mask2former_internimage_h_512_40k_cocostuff164k_to_10k.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/mask2former_internimage_h_512_40k_cocostuff164k_to_10k.log.json) |

</div>

</details>

<details>
<summary> Dataset: Pascal-Context-59 </summary>
<br>
<div>

|   method    |   backbone    | resolution | mIoU (ss/ms) | #param | FLOPs |                                          Config                                           |                                                                                                                        Download                                                                                                                        |
| :---------: | :-----------: | :--------: | :----------: | :----: | :---: | :---------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Mask2Former | InternImage-H |  480x480   | 69.7 / 70.3  | 1.07B  | 867G  | [config](./configs/pascal_context/mask2former_internimage_h_480_40k_pascal_context_59.py) | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/mask2former_internimage_h_480_40k_pascal_context_59.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/mask2former_internimage_h_480_40k_pascal_context_59.log.json) |

</div>

</details>

<details>
<summary> Dataset: NYU-Depth-V2 </summary>
<br>
<div>

|   method    |   backbone    | resolution | mIoU (ss/ms) | #param | FLOPs |                                  Config                                   |                                                                                                          Download                                                                                                          |
| :---------: | :-----------: | :--------: | :----------: | :----: | :---: | :-----------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Mask2Former | InternImage-H |  480x480   | 67.1 / 68.1  | 1.07B  | 867G  | [config](./configs/nyu_depth_v2/mask2former_internimage_h_480_40k_nyu.py) | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/mask2former_internimage_h_480_40k_nyu.pth) \| [log](https://huggingface.co/OpenGVLab/InternImage/raw/main/mask2former_internimage_h_480_40k_nyu.log.json) |

</div>

</details>

<details>
<summary> Dataset: Mapillary </summary>
<br>
<div>

|   method    |    backbone    | resolution | #param | FLOPs |                                      Config                                      |                                                       Download                                                        |
| :---------: | :------------: | :--------: | :----: | :---: | :------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------------------: |
|   UperNet   | InternImage-L  |  512x1024  |  256M  | 3234G |  [config](./configs/mapillary/upernet_internimage_l_512x1024_80k_mapillary.py)   |  [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_l_512x1024_80k_mapillary.pth)   |
|   UperNet   | InternImage-XL |  512x1024  |  368M  | 4022G |  [config](./configs/mapillary/upernet_internimage_xl_512x1024_80k_mapillary.py)  |  [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/upernet_internimage_xl_512x1024_80k_mapillary.pth)  |
|  SegFormer  | InternImage-L  |  512x1024  |  220M  | 1580G | [config](./configs/mapillary/segformer_internimage_l_512x1024_80k_mapillary.py)  | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/segformer_internimage_l_512x1024_80k_mapillary.pth)  |
|  SegFormer  | InternImage-XL |  512x1024  |  330M  | 2364G | [config](./configs/mapillary/segformer_internimage_xl_512x1024_80k_mapillary.py) | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/segformer_internimage_xl_512x1024_80k_mapillary.pth) |
| Mask2Former | InternImage-H  |  896x896   | 1094M  | 7878G | [config](./configs/mapillary/mask2former_internimage_h_896x896_80k_mapillary.py) | [ckpt](https://huggingface.co/OpenGVLab/InternImage/resolve/main/mask2former_internimage_h_896x896_80k_mapillary.pth) |

</div>

</details>

## Evaluation

To evaluate our `InternImage` on ADE20K val, run:

```bash
sh dist_test.sh <config-file> <checkpoint> <gpu-num> --eval mIoU
```

For example, to evaluate the `InternImage-T` with a single GPU:

```bash
python test.py configs/ade20k/upernet_internimage_t_512_160k_ade20k.py pretrained/upernet_internimage_t_512_160k_ade20k.pth --eval mIoU
```

For example, to evaluate the `InternImage-B` with a single node with 8 GPUs:

```bash
sh dist_test.sh configs/ade20k/upernet_internimage_b_512_160k_ade20k.py pretrained/upernet_internimage_b_512_160k_ade20k.pth 8 --eval mIoU
```

## Training

To train an `InternImage` on ADE20K, run:

```bash
sh dist_train.sh <config-file> <gpu-num>
```

For example, to train `InternImage-T` with 8 GPU on 1 node (total batch size 16), run:

```bash
sh dist_train.sh configs/ade20k/upernet_internimage_t_512_160k_ade20k.py 8
```

## Manage Jobs with Slurm

For example, to train `InternImage-XL` with 8 GPU on 1 node (total batch size 16), run:

```bash
GPUS=8 sh slurm_train.sh <partition> <job-name> configs/ade20k/upernet_internimage_xl_640_160k_ade20k.py
```

## Image Demo

To inference a single/multiple image like this.
If you specify image containing directory instead of a single image, it will process all the images in the directory.

```
CUDA_VISIBLE_DEVICES=0 python image_demo.py \
  data/ade/ADEChallengeData2016/images/validation/ADE_val_00000591.jpg \
  configs/ade20k/upernet_internimage_t_512_160k_ade20k.py  \
  checkpoint_dir/seg/upernet_internimage_t_512_160k_ade20k.pth  \
  --palette ade20k
```

## Export

Install `mmdeploy` at first:

```shell
pip install mmdeploy==0.14.0
```

To export a segmentation model from PyTorch to TensorRT, run:

```shell
MODEL="model_name"
CKPT_PATH="/path/to/model/ckpt.pth"

python deploy.py \
    "./deploy/configs/mmseg/segmentation_tensorrt_static-512x512.py" \
    "./configs/ade20k/${MODEL}.py" \
    "${CKPT_PATH}" \
    "./deploy/demo.png" \
    --work-dir "./work_dirs/mmseg/${MODEL}" \
    --device cuda \
    --dump-info
```

For example, to export `upernet_internimage_t_512_160k_ade20k` from PyTorch to TensorRT, run:

```shell
MODEL="upernet_internimage_t_512_160k_ade20k"
CKPT_PATH="/path/to/model/ckpt/upernet_internimage_t_512_160k_ade20k.pth"

python deploy.py \
    "./deploy/configs/mmseg/segmentation_tensorrt_static-512x512.py" \
    "./configs/ade20k/${MODEL}.py" \
    "${CKPT_PATH}" \
    "./deploy/demo.png" \
    --work-dir "./work_dirs/mmseg/${MODEL}" \
    --device cuda \
    --dump-info
```
