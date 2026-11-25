#!/usr/bin/env bash
set -eu

python -m huggingface_hub.commands.huggingface_cli download --resume-download a8cheng/navila-llama3-8b-8f --local-dir checkpoints/navila

python -m huggingface_hub.commands.huggingface_cli download --resume-download a8cheng/navila-siglip-llama3-8b-v1.5-pretrain --local-dir checkpoints/navila_base

python -m huggingface_hub.commands.huggingface_cli download --repo-type dataset --resume-download a8cheng/NaVILA-Dataset --local-dir dataset/NaVILA-Dataset