# Dependency inventory

Inventory generated from the installed virtual environment on 2026-11-13. Direct declarations come from `pyproject.toml`, `requirements.txt`, and `requirements-gpu.txt`; resolved versions and dependency edges come from the repository `venv`. No lockfile was found.

| Ecosystem | Package | Type | Parent(s) | Current | Latest (pip index) | Outdated? | License |
|---|---|---|---|---|---|---|---|
| Python | alembic (pyproject.toml, requirements-gpu.txt, requirements.txt) <br><sub>pyproject.toml: alembic<2,>=1.13; requirements.txt: alembic<2,>=1.13; requirements-gpu.txt: alembic<2,>=1.13</sub> | Direct | Project | 1.20.1 | 1.20.1 | No | MIT |
| Python | altair | Transitive | streamlit | 6.2.2 | 6.2.2 | No | BSD License |
| Python | annotated-types | Transitive | pydantic | 0.8.0 | 0.8.0 | No | MIT |
| Python | anyio | Transitive | httpx, starlette, streamlit | 4.16.0 | 4.16.0 | No | MIT |
| Python | attrs | Transitive | jsonlines, jsonschema, referencing | 26.1.0 | 26.1.0 | No | MIT |
| Python | beautifulsoup4 | Transitive | gdown | 4.15.0 | 4.15.0 | No | MIT License |
| Python | bioc | Transitive | flair | 2.1 | 2.1 | No | MIT License |
| Python | boto3 | Transitive | flair | 1.44.2 | 1.44.2 | No | Apache-2.0 |
| Python | botocore | Transitive | boto3, s3transfer | 1.44.2 | 1.44.2 | No | Apache-2.0 |
| Python | certifi | Transitive | httpcore, httpx, requests | 2026.10.23 | 2026.10.23 | No | Mozilla Public License 2.0 (MPL 2.0) |
| Python | cffi | Transitive | sounddevice, soundfile | 2.1.1 | 2.1.1 | No | MIT-0 |
| Python | charset-normalizer | Transitive | requests | 3.5.2 | 3.5.2 | No | MIT |
| Python | click | Transitive | Wikipedia-API, streamlit, uvicorn | 8.5.0 | 8.5.1 | patch | BSD-3-Clause |
| Python | cloudpickle | Transitive | joblib | 3.1.2 | 3.1.2 | No | BSD License |
| Python | colorama | Transitive | pytest, tqdm | 0.4.6 | 0.4.6 | No | BSD License |
| Python | coloredlogs | Transitive | onnxruntime | 15.0.1 | 15.0.1 | No | MIT License |
| Python | conllu | Transitive | flair | 4.5.3 | 6.1.1 | major | MIT |
| Python | contourpy | Transitive | matplotlib | 1.3.2 | 1.3.2 | No | BSD License |
| Python | cycler | Transitive | matplotlib | 0.12.1 | 0.12.1 | No | BSD License |
| Python | Deprecated | Transitive | flair | 1.3.1 | 1.3.1 | No | MIT License |
| Python | docopt | Transitive | bioc | 0.6.2 | 0.6.2 | No | MIT License |
| Python | exceptiongroup | Transitive | anyio, pytest | 1.3.1 | 1.3.1 | No | MIT License |
| Python | filelock | Transitive | gdown, huggingface_hub, torch, transformers | 4.1.0 | 4.1.0 | No | MIT |
| Python | flair (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: flair; requirements-gpu.txt: flair</sub> | Direct | Project | 0.15.1 | 0.15.1 | No | MIT |
| Python | flatbuffers | Transitive | onnxruntime | 25.12.19 | 25.12.19 | No | Apache Software License |
| Python | fonttools | Transitive | matplotlib | 4.65.0 | 4.65.0 | No | MIT |
| Python | fsspec | Transitive | huggingface_hub, torch | 2026.9.0 | 2026.9.0 | No | BSD-3-Clause |
| Python | ftfy | Transitive | flair | 6.3.1 | 6.3.1 | No | Apache-2.0 |
| Python | gdown | Transitive | flair | 6.5.1 | 6.5.1 | No | MIT License |
| Python | greenlet | Transitive | SQLAlchemy | 3.5.6 | 3.5.6 | No | MIT AND PSF-2.0 |
| Python | grpcio | Transitive | qdrant-client | 1.85.1 | 1.85.1 | No | Apache-2.0 |
| Python | h11 | Transitive | httpcore, uvicorn | 0.16.0 | 0.16.0 | No | MIT License |
| Python | httpcore | Transitive | httpx | 1.0.9 | 1.0.9 | No | BSD-3-Clause |
| Python | httptools | Transitive | streamlit | 0.9.0 | 0.9.0 | No | MIT |
| Python | httpx | Transitive | Wikipedia-API, qdrant-client | 0.28.1 | 0.28.1 | No | BSD License |
| Python | huggingface_hub | Transitive | flair, speechbrain, tokenizers, transformers | 0.36.2 | 2.4.0 | major | Apache Software License |
| Python | humanfriendly | Transitive | coloredlogs | 10.0 | 10.0 | No | MIT License |
| Python | HyperPyYAML | Transitive | speechbrain | 1.2.3 | 1.2.3 | No | Apache Software License |
| Python | idna | Transitive | anyio, httpx, requests | 3.20 | 3.20 | No | BSD-3-Clause |
| Python | ImageIO | Transitive | scikit-image | 2.38.0 | 2.38.0 | No | BSD-2-Clause |
| Python | imageio-ffmpeg (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: imageio-ffmpeg>=0.6.0; requirements-gpu.txt: imageio-ffmpeg>=0.6.0</sub> | Direct | Project | 0.8.1 | 0.8.1 | No | BSD License |
| Python | iniconfig | Transitive | pytest | 2.3.1 | 2.3.1 | No | MIT |
| Python | intervaltree | Transitive | bioc | 3.2.1 | 3.2.1 | No | Apache-2.0 |
| Python | itsdangerous | Transitive | streamlit | 2.2.0 | 2.2.0 | No | BSD License |
| Python | Jinja2 | Transitive | altair, mpld3, pydeck, torch | 3.1.6 | 3.1.6 | No | BSD License |
| Python | jmespath | Transitive | boto3, botocore | 1.1.0 | 1.1.0 | No | MIT License |
| Python | joblib | Transitive | scikit-learn, speechbrain | 1.6.0 | 1.6.0 | No | BSD-3-Clause |
| Python | jsonlines | Transitive | bioc | 4.0.0 | 4.0.0 | No | BSD License |
| Python | jsonschema | Transitive | altair | 4.26.0 | 4.26.0 | No | MIT |
| Python | jsonschema-specifications | Transitive | jsonschema | 2025.9.1 | 2025.9.1 | No | MIT |
| Python | kiwisolver | Transitive | matplotlib | 1.5.1 | 1.5.1 | No | BSD License |
| Python | langdetect | Transitive | flair | 1.0.9 | 1.0.9 | No | Apache Software License |
| Python | lazy-loader | Transitive | scikit-image | 0.6 | 0.6 | No | BSD-3-Clause |
| Python | llvmlite | Transitive | numba | 0.50.0 | 0.50.0 | No | Unknown |
| Python | lxml | Transitive | bioc, flair | 6.1.3 | 6.1.3 | No | BSD-3-Clause |
| Python | Mako | Transitive | alembic | 1.4.3 | 1.4.3 | No | MIT |
| Python | MarkupSafe | Transitive | Jinja2, Mako | 3.0.4 | 3.0.4 | No | BSD-3-Clause |
| Python | matplotlib | Transitive | flair, mpld3 | 3.10.9 | 3.10.9 | No | Python Software Foundation License |
| Python | more-itertools | Transitive | flair, openai-whisper | 11.1.0 | 11.1.0 | No | MIT |
| Python | mpld3 | Transitive | flair | 0.5.12 | 0.5.12 | No | BSD License |
| Python | mpmath | Transitive | sympy | 1.3.0 | 1.4.1 | minor | BSD License |
| Python | narwhals | Transitive | altair | 2.28.0 | 2.28.0 | No | MIT |
| Python | networkx | Transitive | scikit-image, torch | 3.4.2 | 3.4.2 | No | BSD License |
| Python | numba (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: numba; requirements-gpu.txt: numba</sub> | Direct | Project | 0.68.1 | 0.68.1 | No | BSD License |
| Python | numpy (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: numpy>=1.26.4; requirements-gpu.txt: numpy>=1.26.4</sub> | Direct | Project | 2.2.6 | 2.2.6 | No | BSD License |
| Python | nvidia-cublas (requirements-gpu.txt) <br><sub>requirements-gpu.txt: nvidia-cublas>=13.8.0.4</sub> | Direct | Project | Not installed | Not queried | Unresolved | Unknown |
| Python | nvidia-cuda-runtime (requirements-gpu.txt) <br><sub>requirements-gpu.txt: nvidia-cuda-runtime>=13.4.92</sub> | Direct | Project | Not installed | Not queried | Unresolved | Unknown |
| Python | nvidia-cudnn-cu13 (requirements-gpu.txt) <br><sub>requirements-gpu.txt: nvidia-cudnn-cu13>=9.26.0.51</sub> | Direct | Project | Not installed | Not queried | Unresolved | Unknown |
| Python | onnxruntime (requirements.txt) <br><sub>requirements.txt: onnxruntime>=1.19.0</sub> | Direct | Project | 1.23.2 | 1.23.2 | No | MIT License |
| Python | onnxruntime-gpu (requirements-gpu.txt) <br><sub>requirements-gpu.txt: onnxruntime-gpu>=1.19.0</sub> | Direct | Project | Not installed | Not queried | Unresolved | Unknown |
| Python | openai-whisper (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: openai-whisper>=20231117; requirements-gpu.txt: openai-whisper>=20231117</sub> | Direct | Project | 20250625 | 20250625 | No | MIT |
| Python | opencv-contrib-python (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: opencv-contrib-python<4.12,>=4.10; requirements-gpu.txt: opencv-contrib-python<4.12,>=4.10</sub> | Direct | Project | 4.11.0.86 | 5.0.0.93 | major | Apache Software License |
| Python | opencv-python | Transitive | uniface | 5.0.0.93 | 5.0.0.93 | No | Apache Software License |
| Python | packaging | Transitive | altair, huggingface_hub, lazy-loader, matplotlib, onnxruntime, pytest, scikit-image, silero-vad, speechbrain, streamlit, transformers | 26.3 | 26.3 | No | Apache-2.0 OR BSD-2-Clause |
| Python | pandas (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: pandas>=2.2.3; requirements-gpu.txt: pandas>=2.2.3</sub> | Direct | Project | 2.3.3 | 2.3.3 | No | BSD License |
| Python | pillow (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: Pillow>=10.0; requirements-gpu.txt: Pillow>=10.0</sub> | Direct | Project | 12.3.0 | 12.3.0 | No | MIT-CMU |
| Python | pluggy | Transitive | pytest | 1.7.0 | 1.7.0 | No | MIT License |
| Python | portalocker | Transitive | qdrant-client | 4.4.2 | 4.4.2 | No | BSD-3-Clause |
| Python | pptree | Transitive | flair | 3.1 | 3.1 | No | Unknown |
| Python | protobuf | Transitive | onnxruntime, qdrant-client, streamlit | 7.36.2 | 7.36.2 | No | 3-Clause BSD License |
| Python | psycopg (pyproject.toml, requirements-gpu.txt, requirements.txt) <br><sub>pyproject.toml: psycopg[binary]<4,>=3.2; requirements.txt: psycopg[binary]<4,>=3.2; requirements-gpu.txt: psycopg[binary]<4,>=3.2</sub> | Direct | Project | 3.3.8 | 3.3.9 | patch | LGPL-3.0-only |
| Python | psycopg-binary | Transitive | psycopg | 3.3.8 | 3.3.9 | patch | LGPL-3.0-only |
| Python | pyarrow | Transitive | streamlit | 25.0.1 | 25.0.1 | No | Apache-2.0 |
| Python | pycparser | Transitive | cffi | 3.11 | 3.11 | No | BSD-3-Clause |
| Python | pydantic | Transitive | qdrant-client | 2.14.3 | 2.14.3 | No | MIT |
| Python | pydantic_core | Transitive | pydantic | 2.50.4 | 2.50.4 | No | MIT |
| Python | pydeck | Transitive | streamlit | 0.9.3 | 0.9.3 | No | Apache License 2.0 |
| Python | Pygments | Transitive | pytest | 2.21.0 | 2.21.0 | No | BSD-2-Clause |
| Python | pyparsing | Transitive | matplotlib | 3.3.3 | 3.3.3 | No | MIT |
| Python | pyreadline3 | Transitive | humanfriendly | 3.5.6 | 3.5.6 | No | BSD License |
| Python | pytest (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: pytest>=8.0; requirements-gpu.txt: pytest>=8.0</sub> | Direct | Project | 9.2.0 | 9.2.0 | No | MIT |
| Python | python-dateutil | Transitive | botocore, flair, matplotlib, pandas | 2.9.0.post0 | 3.0.0 | major | BSD License |
| Python | python-dotenv (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: python-dotenv<2,>=1.0; requirements-gpu.txt: python-dotenv<2,>=1.0</sub> | Direct | Project | 1.2.4 | 1.2.4 | No | BSD-3-Clause |
| Python | python-multipart | Transitive | streamlit | 0.0.32 | 0.0.32 | No | Apache-2.0 |
| Python | pytorch_revgrad | Transitive | flair | 0.2.0 | 0.2.0 | No | MIT License |
| Python | pytz | Transitive | pandas | 2026.6 | 2026.6 | No | MIT License |
| Python | PyYAML | Transitive | HyperPyYAML, huggingface_hub, transformers | 6.0.3 | 6.0.3 | No | MIT License |
| Python | qdrant-client (pyproject.toml, requirements-gpu.txt, requirements.txt) <br><sub>pyproject.toml: qdrant-client<2,>=1.19; requirements.txt: qdrant-client<2,>=1.19; requirements-gpu.txt: qdrant-client<2,>=1.19</sub> | Direct | Project | 1.20.0 | 1.20.0 | No | Apache Software License |
| Python | referencing | Transitive | jsonschema, jsonschema-specifications | 0.37.0 | 0.37.0 | No | MIT |
| Python | regex | Transitive | flair, segtok, tiktoken, transformers | 2026.9.29 | 2026.9.29 | No | Apache-2.0 AND CNRI-Python |
| Python | requests | Transitive | gdown, huggingface_hub, speechbrain, streamlit, tiktoken, transformers, uniface | 2.34.2 | 2.34.2 | No | Apache Software License |
| Python | rpds-py | Transitive | jsonschema, referencing | 0.30.0 | 0.30.0 | No | MIT |
| Python | ruamel.yaml | Transitive | HyperPyYAML | 0.18.17 | 0.19.1 | minor | MIT License |
| Python | ruamel.yaml.clib | Transitive | ruamel.yaml | 0.2.15 | 0.2.15 | No | MIT License |
| Python | s3transfer | Transitive | boto3 | 0.19.3 | 0.19.3 | No | Apache Software License |
| Python | safetensors | Transitive | transformers | 0.8.0 | 0.8.0 | No | Apache Software License |
| Python | scikit-image | Transitive | uniface | 0.25.2 | 0.25.2 | No | BSD License |
| Python | scikit-learn | Transitive | flair | 1.7.2 | 1.7.2 | No | BSD-3-Clause |
| Python | scipy (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: scipy>=1.14.1; requirements-gpu.txt: scipy>=1.14.1</sub> | Direct | Project | 1.15.3 | 1.15.3 | No | BSD License |
| Python | segtok | Transitive | flair | 1.5.11 | 1.5.11 | No | MIT License |
| Python | sentencepiece | Transitive | speechbrain | 0.2.3 | 0.2.3 | No | Apache-2.0 |
| Python | setuptools | Transitive | torch | 84.2.1 | 84.2.1 | No | MIT |
| Python | silero-vad (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: silero-vad>=6.2.2; requirements-gpu.txt: silero-vad>=6.2.2</sub> | Direct | Project | 6.2.3 | 6.2.3 | No | MIT License |
| Python | six | Transitive | langdetect, python-dateutil | 1.17.0 | 1.17.0 | No | MIT License |
| Python | sortedcontainers | Transitive | intervaltree | 2.4.0 | 2.4.0 | No | Apache Software License |
| Python | sounddevice (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: sounddevice>=0.5.0; requirements-gpu.txt: sounddevice>=0.5.0</sub> | Direct | Project | 0.5.6 | 0.5.6 | No | MIT |
| Python | soundfile | Transitive | speechbrain | 0.14.0 | 0.14.0 | No | BSD License |
| Python | soupsieve | Transitive | beautifulsoup4 | 2.10 | 2.10 | No | MIT |
| Python | speechbrain (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: speechbrain>=1.0; requirements-gpu.txt: speechbrain>=1.0</sub> | Direct | Project | 1.1.2 | 1.1.2 | No | Apache Software License |
| Python | SQLAlchemy (pyproject.toml, requirements-gpu.txt, requirements.txt) <br><sub>pyproject.toml: SQLAlchemy<3,>=2.0; requirements.txt: SQLAlchemy<3,>=2.0; requirements-gpu.txt: SQLAlchemy<3,>=2.0</sub> | Direct | Project | 2.0.57 | 2.0.57 | No | MIT |
| Python | sqlitedict | Transitive | flair | 2.1.0 | 2.1.0 | No | Apache Software License |
| Python | starlette | Transitive | streamlit | 1.7.0 | 1.7.0 | No | BSD-3-Clause |
| Python | streamlit (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: streamlit>=1.40; requirements-gpu.txt: streamlit>=1.40</sub> | Direct | Project | 1.65.0 | 1.65.0 | No | Apache-2.0 |
| Python | sympy | Transitive | onnxruntime, torch | 1.14.0 | 1.14.0 | No | BSD License |
| Python | tabulate | Transitive | flair | 0.10.0 | 0.10.0 | No | MIT |
| Python | tenacity | Transitive | Wikipedia-API | 9.1.4 | 9.2.1 | minor | Apache Software License |
| Python | threadpoolctl | Transitive | scikit-learn | 3.8.0 | 3.8.0 | No | BSD-3-Clause |
| Python | tifffile | Transitive | scikit-image | 2025.5.10 | 2025.5.10 | No | BSD-3-Clause |
| Python | tiktoken | Transitive | openai-whisper | 0.14.0 | 0.14.0 | No | MIT |
| Python | tokenizers | Transitive | transformers | 0.22.2 | 0.23.3 | minor | Apache Software License |
| Python | toml | Transitive | streamlit | 0.10.2 | 0.10.2 | No | MIT License |
| Python | tomli | Transitive | alembic, pytest | 2.5.0 | 2.5.0 | No | MIT |
| Python | torch (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: torch>=2.2; requirements-gpu.txt: torch==2.11.0+cu128</sub> | Direct | Project | 2.14.1 | 2.14.1 | No | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT |
| Python | torchaudio | Transitive | speechbrain | 2.11.1 | 2.11.1 | No | BSD License |
| Python | tqdm | Transitive | bioc, flair, gdown, huggingface_hub, openai-whisper, speechbrain, transformers, uniface | 4.70.1 | 4.70.1 | No | MPL-2.0 |
| Python | transformer-smaller-training-vocab | Transitive | flair | 0.4.2 | 0.4.2 | No | MIT License |
| Python | transformers (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: transformers; requirements-gpu.txt: transformers</sub> | Direct | Project | 4.57.6 | 5.20.2 | major | Apache Software License |
| Python | typing_extensions | Transitive | SQLAlchemy, alembic, altair, anyio, beautifulsoup4, exceptiongroup, gdown, grpcio, huggingface_hub, psycopg, pydantic, pydantic_core, referencing, soundfile, starlette, streamlit, torch, typing-inspection, uvicorn | 4.16.0 | 4.16.0 | No | PSF-2.0 |
| Python | typing-inspection | Transitive | pydantic | 0.4.5 | 0.4.5 | No | MIT |
| Python | tzdata | Transitive | pandas, psycopg | 2026.6 | 2026.6 | No | Apache-2.0 |
| Python | uniface (requirements-gpu.txt, requirements.txt) <br><sub>requirements.txt: uniface[cpu]>=4.0.0; requirements-gpu.txt: uniface[gpu]>=4.0.0</sub> | Direct | Project | 4.1.0 | 4.1.0 | No | MIT |
| Python | urllib3 | Transitive | botocore, gdown, qdrant-client, requests | 2.8.0 | 2.8.0 | No | MIT |
| Python | uvicorn | Transitive | streamlit | 0.54.0 | 0.54.0 | No | BSD-3-Clause |
| Python | watchdog | Transitive | streamlit | 6.0.0 | 6.0.0 | No | Apache Software License |
| Python | wcwidth | Transitive | ftfy | 0.9.4 | 0.9.4 | No | MIT License |
| Python | websockets | Transitive | streamlit | 16.1.1 | 16.1.1 | No | BSD-3-Clause |
| Python | Wikipedia-API | Transitive | flair | 0.16.0 | 0.16.0 | No | MIT License |
| Python | wrapt | Transitive | Deprecated | 2.5.2 | 2.5.2 | No | BSD-2-Clause |
