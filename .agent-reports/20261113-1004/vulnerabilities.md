# Vulnerability assessment

`pip-audit 2.10.1` scanned the installed virtual environment on 2026-11-13. It reported 71 package/advisory matches across 5 packages. Duplicate records sharing CVE/GHSA aliases are combined below. Severity uses OSV CVSS vectors when available; CVSS 3.x base scores were calculated from the published vectors, and GitHub severity labels are used for CVSS 4.0 records where numeric scores were not supplied.

| Package | Version | Direct/Transitive | CVE/GHSA | Severity (CVSS) | Fixed in | Top-level package to bump | Major jump? |
|---|---|---|---|---|---|---|---|
| pillow | 12.3.0 | Direct | CVE-2026-112393 / GHSA-332p-7hrc-92wf | Critical (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112900 / GHSA-w889-685w-c8fh | Critical (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112390 / GHSA-22hg-r758-rrw9 | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112399 / GHSA-5xm2-6676-qcp9 | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112400 / GHSA-65qm-jvmh-6pqg | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112404 / GHSA-c6hw-5grf-ff96 | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112406 / GHSA-f2g6-542v-9j58 | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112892 / GHSA-gg2r-wvfm-q9rx | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112893 / GHSA-j4m9-6w36-pw47 | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112894 / GHSA-jg86-v3jv-hrpm | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112895 / GHSA-p4wg-p73j-c528 | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112897 / GHSA-q45j-58j2-45rg | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-128067 / GHSA-xcvg-w56q-r89m | High (score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96640 / GHSA-mrfp-p49p-3hf2 | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96778 / GHSA-g7cr-3p24-7wf7 | High (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| transformers | 4.57.6 | Direct | CVE-2026-80047 / GHSA-x9r9-c232-4q39 | High (7.8, CVSS 3.x) | Not specified | flair, transformers | Unknown |
| soupsieve | 2.10 | Transitive | CVE-2026-126190 / GHSA-mmhr-3c5m-f64f | High (7.5, CVSS 4.0) | 4.0.0 | flair | Yes |
| filelock | 4.1.0 | Transitive | CVE-2026-112940 / GHSA-v4x8-3wr5-3wq8 | High (7.1, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| pillow | 12.3.0 | Direct | CVE-2026-112896 / GHSA-pchr-8j38-3x4p | High (7.1, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| filelock | 4.1.0 | Transitive | CVE-2026-112911 / GHSA-9c4x-gm8v-wgc4 | Medium (6.3, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112909 / GHSA-69hj-f68j-2879 | Medium (6.1, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112934 / GHSA-fj95-fr6c-h845 | Medium (6.1, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112937 / GHSA-jqc4-5cvw-7w85 | Medium (6.1, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| pillow | 12.3.0 | Direct | CVE-2026-112398 / GHSA-5x8w-8jj5-q52h | Medium (5.9, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112403 / GHSA-8g5g-8vmr-9782 | Medium (5.9, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96639 / GHSA-v9pv-5gc8-w2m6 | Medium (5.9, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | GHSA-78g4-xqwv-q3g8 | Medium (5.9, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| sqlitedict | 2.1.0 | Transitive | CVE-2024-35515 / GHSA-g4r7-86gm-pgqc | Medium (5.9, CVSS 3.x) | Not specified | flair | Unknown |
| transformers | 4.57.6 | Direct | CVE-2025-14929 | Medium (5.9, CVSS 3.x) | Not specified | flair, transformers | Unknown |
| transformers | 4.57.6 | Direct | CVE-2026-1839 / GHSA-69w3-r845-3855 | Medium (5.9, CVSS 3.x) | 5.0.0, 5.0.0rc3 | flair, transformers | Yes |
| transformers | 4.57.6 | Direct | CVE-2026-4372 / GHSA-29pf-2h5f-8g72 | Medium (5.9, CVSS 3.x) | 5.3.0 | flair, transformers | Yes |
| filelock | 4.1.0 | Transitive | CVE-2026-112938 / GHSA-m462-7rxw-wvpg | Medium (5.8, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112915 / GHSA-cwqr-hh33-gh44 | Medium (5.5, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| transformers | 4.57.6 | Direct | CVE-2026-5241 / GHSA-fgcw-684q-jj6r | Medium (5.5, CVSS 3.x) | 5.5.0 | flair, transformers | Yes |
| filelock | 4.1.0 | Transitive | CVE-2026-112908 / GHSA-6627-m3xw-93mp | Medium (5.3, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112910 / GHSA-8mx5-7m5m-r77g | Medium (5.3, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112914 / GHSA-crv4-6mhj-j5jh | Medium (5.3, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| pillow | 12.3.0 | Direct | CVE-2026-112902 / GHSA-xvh5-g6gv-559v | Medium (5.2, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96644 / GHSA-9v9v-9qvf-h2hj | Medium (5.2, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112391 / GHSA-254f-3936-288h | Medium (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112401 / GHSA-74r2-7ff9-mjj2 | Medium (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112891 / GHSA-fc9g-5qg7-mf45 | Medium (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112899 / GHSA-vx6w-vv9f-6gvg | Medium (CVSS 4.0; score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-128066 / GHSA-wqgw-9xfh-qf2g | Medium (score unavailable) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| filelock | 4.1.0 | Transitive | CVE-2026-112906 / GHSA-2g95-wg33-c5x2 | Medium (4.7, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112935 / GHSA-fq56-3cx3-fjxp | Medium (4.7, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112939 / GHSA-rfpc-qcw5-3pc4 | Medium (4.7, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| pillow | 12.3.0 | Direct | CVE-2026-112394 / GHSA-4558-3h8r-v8xp | Medium (4.3, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| transformers | 4.57.6 | Direct | CVE-2026-9856 / GHSA-xrqw-3rrv-vx5w | Medium (4.3, CVSS 3.x) | 5.10.0 | flair, transformers | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112392 / GHSA-27h8-gf7j-v5hc | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112396 / GHSA-4rr5-89j8-mwwm | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112397 / GHSA-58r4-6rv3-gfh8 | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112402 / GHSA-7mwm-ghpf-9vrm | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112405 / GHSA-cp9v-662q-vvx9 | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-112901 / GHSA-xgh8-jp6q-p5x8 | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96636 / GHSA-p8hx-v2p6-rp84 | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96637 / GHSA-g842-9rc4-69pw | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96638 / GHSA-24rc-8hj2-v98c | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96641 / GHSA-4rm8-3hmm-39fg | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96642 / GHSA-3j72-p6qg-6xp7 | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| pillow | 12.3.0 | Direct | CVE-2026-96643 / GHSA-g4qv-2jxx-769h | Low (3.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| filelock | 4.1.0 | Transitive | CVE-2026-112913 / GHSA-9vhv-jxww-xfm5 | Low (3.3, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112941 / GHSA-wfhq-q4j2-c37m | Low (3.3, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| pillow | 12.3.0 | Direct | CVE-2026-112395 / GHSA-462x-pgg6-55fp | Low (2.6, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
| filelock | 4.1.0 | Transitive | CVE-2026-112907 / GHSA-567q-5qvw-pf92 | Low (2.5, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| filelock | 4.1.0 | Transitive | CVE-2026-112912 / GHSA-9j6q-wvj5-jgjg | Low (2.5, CVSS 3.x) | 4.2.1 | flair, openai-whisper, silero-vad, speechbrain, torch, transformers | No |
| pillow | 12.3.0 | Direct | CVE-2026-114501 / GHSA-654x-cwwv-5j9c | Low (1.5, CVSS 3.x) | 13.0.0 | flair, pillow, streamlit, uniface | Yes |
