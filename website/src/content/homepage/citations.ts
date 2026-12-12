// Preserve the published project keys and the capitalization of both acronyms.
const papers = [
  `@InProceedings{Wang_2026_CVPR,
    author    = {Wang, Rui and Wu, Huisi and Qin, Jing},
    title     = {{OSA}: Echocardiography Video Segmentation via Orthogonalized State Update and Anatomical Prior-aware Feature Enhancement},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {1428-1438}
}`,
  `@InProceedings{Wang_ICCV25_GDKVM,
    author    = {Wang, Rui and Sun, Yimu and Guo, Jingxing and Wu, Huisi and Qin, Jing},
    title     = {{GDKVM}: Echocardiography Video Segmentation via Spatiotemporal Key-Value Memory with Gated Delta Rule},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {12191-12200}
}`,
];

const websites = [
  { project: 'OSA', url: 'https://wangrui2025.github.io/osa/' },
  { project: 'GDKVM', url: 'https://wangrui2025.github.io/GDKVM/' },
].map(({ project, url }) => String.raw`@misc{${project}_website,
    key          = {${project}},
    title        = {{${project}} Project Website},
    howpublished = {\url{${url}}}
}`);

export function citations(lang: 'en' | 'zh') {
  return [
    {
      id: 'bibtex-content',
      title: lang === 'zh' ? '论文 · OSA 与 GDKVM' : 'Papers · OSA & GDKVM',
      bibtex: papers.join('\n\n'),
    },
    {
      id: 'bibtex-websites',
      title: lang === 'zh' ? '项目网页 · OSA 与 GDKVM' : 'Project websites · OSA & GDKVM',
      bibtex: websites.join('\n\n'),
    },
  ];
}
