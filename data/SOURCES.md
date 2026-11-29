# Dataset sources and terms

RoCo-Bench is a derived benchmark assembled from CARRADA, FloW-RI and RADIal. Credit for the original recordings and upstream annotations belongs to their respective creators. RoCo-Bench does not imply endorsement by those creators.

Our preparation selects paired frames, provides benchmark-specific splits and RGB/RDM detection annotations (including adapted or refined boxes), and reorganizes files into a common format. These annotations and splits should not be presented as the original authors' unchanged release.

## Sources

| Dataset | Original work | Official source | Data terms |
| --- | --- | --- | --- |
| CARRADA | Ouaknine et al., ICPR 2020 (proceedings published 2021) | [Project and download](https://arthurouaknine.github.io/codeanddata/carrada), [repository](https://github.com/valeoai/carrada_dataset) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The repository's GPL-3.0 code license is separate. |
| FloW-RI | Cheng et al., ICCV 2021 | [FloW-Dataset](https://github.com/ORCAUBOAT/FloW-Dataset) | The official repository directs users to apply for access. A public data-redistribution license has not been verified. |
| RADIal | Rebut et al., CVPR 2022 | [RADIal](https://github.com/valeoai/RADIal) | Download instructions are public, but a public data-redistribution license has not been verified. |

## Use and redistribution

The GrokRoCo software license does not license third-party images, radar data or upstream annotations. These terms also apply to example samples.

The CARRADA-derived component, including our adapted annotations, is provided under CC BY-NC-SA 4.0: retain attribution and notices, identify modifications, use it only for noncommercial purposes, and share adaptations under the same license. See the [full legal terms](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en).

Public rehosting of the FloW-RI and RADIal components is pending confirmation of applicable redistribution terms or permission from the rights holders. Obtain the original data through the official sources in the meantime. Citation alone does not establish permission to redistribute. No blanket license is assigned to the combined dataset.

## Planned release license

The proposed license for RoCo-Bench contributions is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is the intended release policy, not a grant of rights in third-party material for which permission is still pending.

CARRADA-derived material retains its existing CC BY-NC-SA 4.0 terms. FloW-RI and RADIal will be included in a public release only after the applicable rights holders authorize the planned redistribution of processed samples and adapted annotations. Permission must also cover downstream reuse under the proposed terms; permission merely to host downloads does not establish this. If upstream terms differ, those components will be identified separately under their authorized terms.

The software license remains separate. No upstream endorsement is implied.

## References

Please cite our paper and all three original dataset papers when using the full RoCo-Bench benchmark. For a single component, cite its original dataset paper alongside ours.

RoCoDet / RoCo-Bench: arXiv link and BibTeX to be added.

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
