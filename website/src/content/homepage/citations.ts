// Preserve the published project keys and the capitalization of both acronyms.
const papers = [
  {
    project: 'OSA',
    venue: 'CVPR 2026',
    bibtex: `@InProceedings{Wang_2026_CVPR,
    author    = {Wang, Rui and Wu, Huisi and Qin, Jing},
    title     = {{OSA}: Echocardiography Video Segmentation via Orthogonalized State Update and Anatomical Prior-aware Feature Enhancement},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {1428-1438}
}`,
  },
  {
    project: 'GDKVM',
    venue: 'ICCV 2025',
    bibtex: `@InProceedings{Wang_ICCV25_GDKVM,
    author    = {Wang, Rui and Sun, Yimu and Guo, Jingxing and Wu, Huisi and Qin, Jing},
    title     = {{GDKVM}: Echocardiography Video Segmentation via Spatiotemporal Key-Value Memory with Gated Delta Rule},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {12191-12200}
}`,
  },
];

const websites = [
  { project: 'OSA', url: 'https://wangrui2025.github.io/osa/' },
  { project: 'GDKVM', url: 'https://wangrui2025.github.io/GDKVM/' },
];

export function citations(lang: 'en' | 'zh') {
  return [
    ...papers.map(({ project, venue, bibtex }) => ({
      id: project === 'GDKVM' ? 'bibtex-content' : `bibtex-${project.toLowerCase()}`,
      title: `${project} · ${venue}`,
      bibtex,
    })),
    ...websites.map(({ project, url }) => ({
      id: `bibtex-${project.toLowerCase()}-website`,
      title: lang === 'zh' ? `${project} 项目网页` : `${project} project website`,
      bibtex: String.raw`@misc{${project}_website,
    key          = {${project}},
    title        = {{${project}} Project Website},
    howpublished = {\url{${url}}}
}`,
    })),
  ];
}
