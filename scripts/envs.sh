#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}
base=$("$PY" -c 'import site;print(site.getsitepackages()[0])')
export CUDA_VISIBLE_DEVICES=""
for name in manta; do
  v="$PWD/.envs/$name"
  if [[ ! -e "$v/bin/python" ]]; then "$PY" -m venv --without-pip "$v"; fi
  s=$("$v/bin/python" -c 'import site;print(site.getsitepackages()[0])')
  for p in torch torch-*.dist-info torchgen functorch nvidia triton triton-*.dist-info flash_attn flash_attn*.so flash_attn-*.dist-info; do
    for file in "$base"/$p; do if [[ -e "$file" ]];then ln -sfn "$file" "$s/"; fi; done
  done
  cat > "$v/bin/torchrun" <<EOF
#!/bin/bash
exec "$v/bin/python" -m torch.distributed.run "\$@"
EOF
  chmod +x "$v/bin/torchrun"
  grep -v '^torch==' data/vendor/manta/requirements.txt > "$v/req.txt"
  pkgs=(-r "$v/req.txt" sentencepiece protobuf==4.25.6)
  uv pip install --excludes scripts/shared.txt --python "$v/bin/python" "${pkgs[@]}" 'setuptools<81' 'sympy==1.14.0' typing-extensions networkx jinja2 filelock fsspec packaging einops
  "$v/bin/python" -c 'import torch,transformers;print(torch.__version__,transformers.__version__)'
done
