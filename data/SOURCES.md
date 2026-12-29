# Dataset sources and terms

RoCo-Bench uses synchronized RGB and radar recordings from three datasets. We selected frame pairs, defined splits, adapted the bounding boxes in each modality and organized the files by sequence.

## Sources

| Dataset | Original work | Official source | Data terms |
| --- | --- | --- | --- |
| CARRADA | Ouaknine et al., ICPR 2020 (proceedings published 2021) | [Project and download](https://arthurouaknine.github.io/codeanddata/carrada), [repository](https://github.com/valeoai/carrada_dataset) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The repository's GPL-3.0 code license is separate. |
| FloW-RI | Cheng et al., ICCV 2021 | [FloW-Dataset](https://github.com/ORCAUBOAT/FloW-Dataset) | The official repository directs users to apply for access. A public data-redistribution license has not been verified. |
| RADIal | Rebut et al., CVPR 2022 | [RADIal](https://github.com/valeoai/RADIal) | Download instructions are public, but a public data-redistribution license has not been verified. |

## Use and redistribution

The CARRADA component and adapted annotations use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en). Credit the authors, retain notices, identify modifications, restrict use to noncommercial purposes and share adaptations under the same license.

Redistribution permission for FloW-RI and RADIal is pending confirmation. Refer to the official sources above for access. These terms also apply to examples. The proposed CC BY-NC-SA 4.0 license for our contributions is subject to upstream permissions. The repository's MIT license covers the original software.

## References

Please cite *Towards Projection-Free Radar–Optical Co-Detection* and the source datasets you use.

```bibtex
@inproceedings{ouaknine2021carrada,
  author = {Ouaknine, Arthur and Newson, Alasdair and Rebut, Julien and Tupin, Florence and Perez, Patrick},
  title = {{CARRADA} Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations},
  booktitle = {2020 25th International Conference on Pattern Recognition (ICPR)},
  year = {2021},
  pages = {5068--5075},
  doi = {10.1109/ICPR48806.2021.9413181}
}

@inproceedings{cheng2021flow,
  author = {Cheng, Yuwei and Zhu, Jiannan and Jiang, Mengxin and Fu, Jie and Pang, Changsong and Wang, Peidong and Sankaran, Kris and Onabola, Olawale and Liu, Yimin and Liu, Dianbo and Bengio, Yoshua},
  title = {{FloW}: A Dataset and Benchmark for Floating Waste Detection in Inland Waters},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year = {2021},
  pages = {10953--10962}
}

@inproceedings{rebut2022radial,
  author = {Rebut, Julien and Ouaknine, Arthur and Malik, Waqas and Perez, Patrick},
  title = {Raw High-Definition Radar for Multi-Task Learning},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2022},
  pages = {17021--17030}
}
```
